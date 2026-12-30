import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from config import CLASS_IDX, CLASSES
from splits import load_splits
from train_eval import describe_split, run

SEEDS = [0, 1, 2]


def prepare(db, splits, variant):
    z = np.load(HERE / "data" / f"{db}_wave.npz")
    keep = np.isin(z["aami"], CLASSES)
    wave, rr, aami, rid = z["wave"][keep], z["rr"][keep], z["aami"][keep], z["record_id"][keep]
    rr_feat = np.stack([rr[:, 0] / rr[:, 2], rr[:, 1] / rr[:, 2], rr[:, 2]], axis=1)
    idx = {k: np.isin(rid, v) for k, v in splits[db].items()}
    mu, sd = rr_feat[idx["train"]].mean(0), rr_feat[idx["train"]].std(0) + 1e-8
    data = {}
    for k, m in idx.items():
        X = wave[m][:, :, None]
        if variant == "wave_rr":
            r = ((rr_feat[m] - mu) / sd).astype(np.float32)
            X = np.concatenate([X, np.repeat(r[:, None, :], X.shape[1], axis=1)], axis=2)
        data[f"X_{k}"] = X.astype(np.float32)
        data[f"y_{k}"] = np.array([CLASS_IDX[a] for a in aami[m]], dtype=np.int64)
    return data


def main():
    splits = load_splits()
    for variant in ["wave_only", "wave_rr"]:
        for db in ["mitdb", "svdb"]:
            data = prepare(db, splits, variant)
            out = HERE / "results" / variant / db
            out.mkdir(parents=True, exist_ok=True)
            dist = describe_split({k: data[f"y_{k}"] for k in ["train", "val", "test"]})
            dist.to_csv(out / "class_distribution.csv")
            print(f"\n=== {variant} / {db} ===\n{dist}")
            run(data, SEEDS, out, f"{variant} {db}")


if __name__ == "__main__":
    main()
