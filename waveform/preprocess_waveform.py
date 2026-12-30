import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from config import AAMI_MAP, BEAT_SYMBOLS, DB_PATHS
from splits import load_splits

FS_OUT = 128
BEFORE, AFTER = 32, 58
LOCAL = 10


def process_record(args):
    db, rec = args
    path = str(DB_PATHS[db] / str(rec))
    sig, fields = wfdb.rdsamp(path, channels=[0])
    fs = fields["fs"]
    x = sig[:, 0]
    x = np.nan_to_num(x)
    b, a = butter(3, [0.5, 40.0], btype="band", fs=fs)
    x = filtfilt(b, a, x)
    if fs != FS_OUT:
        g = np.gcd(int(fs), FS_OUT)
        x = resample_poly(x, FS_OUT // g, int(fs) // g)

    ann = wfdb.rdann(path, "atr")
    beats = [(s, sym) for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS]
    t = np.array([b[0] for b in beats]) / fs
    pos = np.round(t * FS_OUT).astype(int)
    rr = np.diff(t)

    waves, feats, labels, samples = [], [], [], []
    for i in range(1, len(beats) - 1):
        lo, hi = pos[i] - BEFORE, pos[i] + AFTER
        if lo < 0 or hi > len(x):
            continue
        w = x[lo:hi]
        w = (w - w.mean()) / (w.std() + 1e-8)
        local = rr[max(0, i - LOCAL):min(len(rr), i + LOCAL)].mean()
        waves.append(w.astype(np.float32))
        feats.append([rr[i - 1], rr[i], local])
        labels.append(AAMI_MAP[beats[i][1]])
        samples.append(int(beats[i][0]))
    return (np.array(waves, dtype=np.float32).reshape(-1, BEFORE + AFTER),
            np.array(feats, dtype=np.float32).reshape(-1, 3),
            np.array(labels), np.full(len(labels), rec), np.array(samples))


def main():
    splits = load_splits()
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    for db in ["mitdb", "svdb"]:
        recs = sorted(set(sum(splits[db].values(), [])))
        with Pool(6) as pool:
            res = pool.map(process_record, [(db, r) for r in recs])
        wave, rr, aami, rid, smp = (np.concatenate([r[k] for r in res]) for k in range(5))
        np.savez_compressed(out / f"{db}_wave.npz", wave=wave, rr=rr, aami=aami,
                            record_id=rid, sample=smp)
        u, c = np.unique(aami, return_counts=True)
        print(f"{db}: {len(aami)} beats from {len(recs)} records; classes {dict(zip(u, c))}")


if __name__ == "__main__":
    main()
