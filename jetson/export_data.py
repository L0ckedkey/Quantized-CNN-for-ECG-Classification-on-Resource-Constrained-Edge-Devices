import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "waveform"))
from splits import load_splits
from run_waveform import prepare

out = ROOT / "jetson" / "pkg" / "data"
splits = load_splits()
for db in ["mitdb", "svdb"]:
    d = prepare(db, splits, "wave_rr")
    arrs = {}
    for k in ["train", "val", "test"]:
        X = d[f"X_{k}"]
        assert np.allclose(X[:, :, 1:], X[:, :1, 1:])
        arrs[f"wave_{k}"] = X[:, :, 0].copy()
        arrs[f"rr_{k}"] = X[:, 0, 1:].copy()
        arrs[f"y_{k}"] = d[f"y_{k}"]
    np.savez(out / f"{db}_wave_rr.npz", **arrs)
    print(db, {k: v.shape for k, v in arrs.items()})
