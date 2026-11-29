"""Diagnose-Harness zu flashinfer#9670 (b12x: evict_unretained vs. CUDA-Graph).

Fragestellung (aus dem Code bei 77039051 abgeleitet, NICHT gemessen):
  Die Eviction-Liste `keep` wird nur aus den Plänen der laufenden Session
  gebildet, die Eviction selbst läuft aber prozessweit. Eine zweite Session
  (die Lazy-Session von prepare_default() oder eine weitere explizite Session)
  könnte also Cache-Einträge von Plänen einer anderen Session verwerfen, deren
  Kernel in einem CUDA-Graph stecken.

Jedes Szenario läuft in einem eigenen Kindprozess, damit ein Segfault beim
Replay den Bericht nicht mitreißt.

  lazy            Plan A in expliziter Session S1, Graph-Capture, dann
                  unvorbereiteter Plan B -> require_prepared -> prepare_default()
  second-session  wie oben, aber Plan B über eine zweite explizite Session
                  (autotune=False). Prüft, ob ein Gate auf `autotune` reichen würde.

Pro Szenario wird gemessen:
  1. Wurde evict_unretained aufgerufen, von wo, und lagen die Programme von
     Plan A in `keep`?
  2. Wie viele Cache-Einträge mit Programmen von Plan A gab es davor/danach?
  3. Sind die Programme von Plan A nach gc.collect() noch in
     _RESIDENT_PROGRAMS (WeakValueDictionary -> fehlt = Executable eingesammelt)?
  4. Läuft g.replay() durch, und stimmt das Ergebnis noch?

Voraussetzung: Linux (oder WSL2) mit SM120/SM121-GPU, torch mit CUDA,
nvidia-cutlass-dsl >= 4.6.0 und eine flashinfer-Installation, die `b12x`
bereitstellt (Commit 77039051 oder neuer).

Aufruf:  python repro_9670.py            (alle Szenarien)
         python repro_9670.py --mode lazy
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import subprocess
import sys

MODES = ("lazy", "second-session")
SEGFAULT_CODES = {-11, 139, 3221225477}  # Linux-Signal, Shell-Code, Windows 0xC0000005

M, K, N_A, N_B = 8, 4096, 512, 256  # beide Shapes landen auf dem nativen SIMT-Backend


def emit(tag, **data):
    print(f"RESULT {tag} {json.dumps(data, default=str)}", flush=True)


def import_b12x():
    try:
        import b12x  # noqa: F401
    except ImportError:
        import flashinfer.experimental.b12x  # noqa: F401  (registriert das Alias)
        import b12x  # noqa: F401
    import b12x


def cache_entries_with(programs):
    """Anzahl prozessweiter Cache-Einträge, die eines der Programme enthalten."""
    from b12x._lib import compile_plan as cp
    from b12x._lib import program_cache as pc

    def hit(value):
        return bool(set(cp.program_keys(value)) & programs)

    count = 0
    for cache in tuple(pc._CACHES):
        with cache._lock:
            count += sum(hit(v) for v in cache._values.values())
    for cache, _mirrors, _lock in pc._MAPPING_CACHES:
        count += sum(hit(v) for v in list(cache.values()))
    for jit in tuple(cp._NATIVE_JITS):
        for kernel_cache, *_ in jit.device_caches.values():
            count += sum(hit(v) for v in list(kernel_cache.values()))
    return count


def install_eviction_probe(programs_a, log):
    """Umhüllt evict_unretained an beiden Importstellen (session.py:28 und :2218)."""
    from b12x._lib import program_cache as pc
    import b12x.preparation.session as session_module

    original = pc.evict_unretained

    def probe(keep):
        keep = frozenset(keep)
        caller = inspect.stack()[1].function
        before = cache_entries_with(programs_a)
        removed = original(keep)
        after = cache_entries_with(programs_a)
        log.append(
            {
                "caller": caller,
                "keep_size": len(keep),
                "plan_a_in_keep": programs_a <= keep,
                "plan_a_entries_before": before,
                "plan_a_entries_after": after,
                "removed_total": removed,
            }
        )
        return removed

    pc.evict_unretained = probe
    session_module.evict_unretained = probe


def child(mode):
    try:
        import torch
    except ImportError:
        emit("skip", reason="torch ist in dieser Umgebung nicht installiert")
        return

    if not torch.cuda.is_available():
        emit("skip", reason="keine CUDA-GPU sichtbar")
        return
    capability = torch.cuda.get_device_capability(0)
    if capability not in ((12, 0), (12, 1)):
        emit("skip", reason=f"b12x braucht SM120/SM121, gefunden SM{capability[0]}{capability[1]}")
        return

    import_b12x()
    from b12x._lib.compile_plan import _RESIDENT_PROGRAMS
    from b12x.gemm.bf16_gemv import api as gemv
    from b12x.preparation import PreparationSession
    from b12x.preparation.types import PreparedCall

    device = torch.device("cuda", 0)
    if not gemv.is_supported(device):
        emit("skip", reason="gemm.bf16_gemv meldet is_supported() == False")
        return

    torch.manual_seed(0)

    def noop(state):
        return PreparedCall(run=lambda: None)

    # --- Plan A: explizite Session S1, bleibt offen (wie ein Startup-Pass) ---
    x_a = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    w_a = torch.randn(N_A, K, device=device, dtype=torch.bfloat16)
    out_a = torch.empty(M, N_A, device=device, dtype=torch.bfloat16)
    plan_a = gemv.plan(gemv.query_from_call(x_a, w_a, out=out_a))

    s1 = PreparationSession(device=device, autotune=False, compile_workers=0)
    s1.prepare((plan_a.request(name="repro9670:A", prepare_call=noop),))
    programs_a = frozenset(plan_a.prepared.programs)
    emit(
        "plan_a",
        config=plan_a.prepared.selection.config,
        programs=sorted(f"{p.dialect}:{p.name}" for p in programs_a),
        resident=sum(p in _RESIDENT_PROGRAMS for p in programs_a),
        cache_entries=cache_entries_with(programs_a),
    )
    if not programs_a:
        emit("skip", reason="Plan A hat kein natives Programm (Torch-Backend gewählt)")
        return

    eviction_log = []
    install_eviction_probe(programs_a, eviction_log)

    # --- Warm-up und Capture von Plan A ---
    gemv.mm(x_a, w_a, plan=plan_a, out=out_a)
    torch.cuda.synchronize()
    reference = out_a.clone()

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            gemv.mm(x_a, w_a, plan=plan_a, out=out_a)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemv.mm(x_a, w_a, plan=plan_a, out=out_a)
    torch.cuda.synchronize()

    # --- Plan B: neue Shape, andere Session ---
    x_b = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    w_b = torch.randn(N_B, K, device=device, dtype=torch.bfloat16)
    plan_b = gemv.plan(gemv.query_from_call(x_b, w_b))
    if mode == "lazy":
        gemv.mm(x_b, w_b, plan=plan_b)  # unvorbereitet -> prepare_default()
    else:
        s2 = PreparationSession(device=device, autotune=False, compile_workers=0)
        s2.prepare((plan_b.request(name="repro9670:B", prepare_call=noop),))
    torch.cuda.synchronize()

    gc.collect()
    missing = sorted(f"{p.dialect}:{p.name}" for p in programs_a if p not in _RESIDENT_PROGRAMS)
    emit(
        "after_plan_b",
        evictions=eviction_log,
        plan_a_still_prepared=plan_a.prepared is not None,
        plan_a_entries_now=cache_entries_with(programs_a),
        plan_a_programs_collected=missing,
    )

    # --- Replay: hier knallt es, falls ein Modul entladen wurde ---
    emit("replay_start")
    out_a.zero_()
    graph.replay()
    torch.cuda.synchronize()
    emit(
        "replay_done",
        output_matches=bool(torch.equal(out_a, reference)),
        max_abs_diff=float((out_a.float() - reference.float()).abs().max()),
    )


def parse_results(stdout):
    results = {}
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            _, tag, payload = line.split(" ", 2)
            results[tag] = json.loads(payload)
    return results


def verdict(returncode, results):
    if "skip" in results:
        return f"ÜBERSPRUNGEN: {results['skip']['reason']}"
    if returncode in SEGFAULT_CODES and "replay_start" in results:
        return "SEGFAULT beim Replay -> Bug reproduziert"
    if returncode != 0:
        return f"Abbruch mit Code {returncode} (siehe stderr)"
    after = results.get("after_plan_b", {})
    done = results.get("replay_done", {})
    evicted = any(
        not e["plan_a_in_keep"] and e["plan_a_entries_after"] < e["plan_a_entries_before"]
        for e in after.get("evictions", [])
    )
    if not done.get("output_matches", True):
        return "Replay lief, Ergebnis FALSCH -> stille Korruption"
    if after.get("plan_a_programs_collected"):
        return "Programme von Plan A eingesammelt, Replay trotzdem ok (Glück/Timing)"
    if evicted:
        return "Cache-Einträge von Plan A verworfen, Executable lebt noch (Plan hält Referenz) -> kein Crash"
    return "Keine Eviction von Plan A beobachtet -> Hypothese für dieses Szenario nicht bestätigt"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--child", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        child(args.child)
        return

    for mode in (args.mode,) if args.mode else MODES:
        proc = subprocess.run(
            [sys.executable, __file__, "--child", mode],
            capture_output=True,
            text=True,
        )
        results = parse_results(proc.stdout)
        print(f"\n===== Szenario: {mode} =====")
        for tag, data in results.items():
            print(f"  {tag}: {json.dumps(data, ensure_ascii=False, indent=2, default=str)}")
        print(f"  Rückgabecode: {proc.returncode}")
        print(f"  ERGEBNIS: {verdict(proc.returncode, results)}")
        if proc.returncode != 0 and proc.stderr:
            print("  --- stderr (letzte 40 Zeilen) ---")
            print("\n".join(proc.stderr.splitlines()[-40:]))


if __name__ == "__main__":
    main()
