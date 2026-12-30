import json
from collections import Counter

import wfdb

from config import AAMI_MAP, DB_PATHS, ROOT

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

MITDB_VAL = [106, 118, 207, 220, 223]

SVDB_PATTERN = ["train", "test", "train", "train", "val", "train", "test", "train", "train", "test"]


def records(db):
    with open(DB_PATHS[db] / "RECORDS") as f:
        return [int(r) for r in f.read().split()]


def aami_counts(db, rec):
    ann = wfdb.rdann(str(DB_PATHS[db] / str(rec)), "atr")
    return Counter(AAMI_MAP[s] for s in ann.symbol if s in AAMI_MAP)


def build_splits():
    splits = {"mitdb": {"train": [r for r in DS1 if r not in MITDB_VAL],
                        "val": MITDB_VAL,
                        "test": DS2}}
    svdb = records("svdb")
    counts = {r: aami_counts("svdb", r) for r in svdb}
    order = sorted(svdb, key=lambda r: (-counts[r]["S"], -counts[r]["V"], r))
    sv = {"train": [], "val": [], "test": []}
    for i, r in enumerate(order):
        sv[SVDB_PATTERN[i % len(SVDB_PATTERN)]].append(r)
    splits["svdb"] = {k: sorted(v) for k, v in sv.items()}
    return splits


def load_splits():
    path = ROOT / "common" / "splits.json"
    if not path.exists():
        path.write_text(json.dumps(build_splits(), indent=2))
    return json.loads(path.read_text())


if __name__ == "__main__":
    s = load_splits()
    for db in s:
        print(db, {k: len(v) for k, v in s[db].items()})
