"""Runner fuer test_qsa_pending_ring.py gegen die gepatchte metadata.py (sglang#51009).

Braucht echtes torch (CPU reicht), aber kein installiertes sglang/msgspec/triton.
Aufruf (aus dem Lab-Root):
    python run_qsa_ring_test.py
Optional andere Pfade:
    python run_qsa_ring_test.py <metadata.py> <test_qsa_pending_ring.py>
"""
import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path.cwd()
META = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "upstream/sglang/patched/python/sglang/srt/layers/attention/qsa/metadata.py"
TEST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "upstream/sglang/patched/test/registered/unit/layers/attention/test_qsa_pending_ring.py"

try:
    import torch  # noqa: F401  -- echtes torch, keine Attrappe
except ImportError:
    sys.exit("torch fehlt im venv:  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu")


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__path__ = []  # als Paket markieren, damit Untermodule importierbar sind
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


# msgspec nur stubben, wenn nicht installiert
try:
    import msgspec  # noqa: F401
except ImportError:
    class _Struct:
        def __init_subclass__(cls, **kw):
            pass
    stub("msgspec", Struct=_Struct)

for pkg in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.attention",
            "sglang.srt.layers.attention.qsa", "sglang.test", "sglang.test.ci"):
    stub(pkg)

# GPU-Kernel-Modul: wird von den getesteten Funktionen nicht benutzt
stub("sglang.srt.layers.attention.qsa.kernel",
     gather_qsa_compressed_keys=None, qsa_fast_topk=None)
stub("sglang.test.ci.ci_register", register_cpu_ci=lambda **kw: None)
stub("sglang.test.test_utils", CustomTestCase=unittest.TestCase)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


load("sglang.srt.layers.attention.qsa.metadata", META)
mod_t = load("test_qsa_pending_ring", TEST)

suite = unittest.defaultTestLoader.loadTestsFromModule(mod_t)
res = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if res.wasSuccessful() else 1)
