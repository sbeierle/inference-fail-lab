# CASE-007: vLLM #67110 — ROCm wvSplitK Register-Spill bei 3 & 5 Aktivierungszeilen
- Repository: vllm-project/vllm
- Issue: #67110
- Hardware Target: AMD Instinct MI250X (gfx90a, 110 CUs per GCD)
- Symptom: wvSplitK skinny GEMM ist bei 3 und 5 Zeilen 3.1x bis 8.2x langsamer als hipBLASLt; Decode bei 5 parallelen Requests verliert 14 % Tempo.
- Audit-Ergebnis (Ebene 6 -> Ebene 8):
  * Python-Weiche (vllm/model_executor/layers/utils.py:540) routet stur 0 < n <= 5 an ops.wvSplitK.
  * C++-Heuristik WVSPLIT_TILE_GENERIC (csrc/rocm/skinny_gemms_wvsplitk.cu:73-86) drosselt UNRL nur per Sonderregel für __N == 4 auf 1.
  * Bei __N == 3 und __N == 5 bleibt UNRL = 2 aktiv, sprengt bei großem M (sYT > 12, YTILE = 4) bzw. mittlerem M (sYT <= 12, YTILE = 3) das VGPR-Registerbudget und erzwingt Scratch-Memory-Spilling.
- Operator-Hebel: UNRL = 1 ab YTILE * __N >= 12 setzen oder n in (3, 5) in utils.py auf hipBLASLt umleiten.
- Status: AUDITED // COMMENT POSTED // CASE CLOSED
