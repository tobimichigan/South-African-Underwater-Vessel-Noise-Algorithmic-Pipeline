"""Diagnostic only: do Test.csv minutes already exist in the station recordings?
Colab:  %run match_check.py      (vessel_noise_pipeline_v4.py must be in the same folder)
Prints counts only; writes nothing and changes no model or submission."""
import sys, logging
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import vessel_noise_pipeline_v4 as v
logging.disable(logging.INFO)

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/UNDERWATER_ACOUSTIC_DATA")
cfg = v.Config(); cfg.root_path = str(ROOT)
bg, info = v.load_backgrounds(cfg, ROOT)
test_csv = next(ROOT.rglob("Test.csv"))
ids, T = v.load_test(test_csv)

def rows(X):
    A = np.ascontiguousarray(X.reshape(-1, X.shape[-1]).astype(np.float32))
    return A[np.isfinite(A).all(1)]
def keys(A):
    return np.ascontiguousarray(A).view(np.dtype((np.void, A.shape[1] * 4))).ravel()

R, Q = rows(bg), rows(T)
print(f"station minutes (complete rows): {len(R):,}   test minutes: {len(Q):,}")
for name, dec in (("exact float32", None), ("rounded to 0.01 dB", 2), ("rounded to 0.1 dB", 1)):
    a, b = (R, Q) if dec is None else (np.round(R, dec), np.round(Q, dec))
    hits = np.isin(keys(b), keys(a)).sum()
    print(f"{name:20s}: {hits:,} of {len(Q):,} test minutes found in the station recordings")
st = info["station"].to_numpy()
for s in np.unique(st):
    r = rows(bg[st == s]); h = np.isin(keys(np.round(Q, 2)), keys(np.round(r, 2))).sum()
    print(f"  {str(s)[:22]:22s} {len(r):>9,} minutes  matches {h:,}")
