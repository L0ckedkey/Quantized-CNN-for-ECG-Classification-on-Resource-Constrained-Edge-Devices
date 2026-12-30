import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "waveform"))
from splits import load_splits
from train_eval import train_one
from run_waveform import prepare

CONFIGS = {
    "lr1e-3": dict(hp=dict(lr=1e-3), aug=False),
    "lr1e-3_aug": dict(hp=dict(lr=1e-3), aug=True),
    "lr1e-4": dict(hp=dict(lr=1e-4), aug=False),
    "lr1e-4_aug": dict(hp=dict(lr=1e-4), aug=True),
}
SEEDS = [0, 1]
out = ROOT / "tuning" / "tuning_results.csv"
rows = pd.read_csv(out).to_dict("records") if out.exists() else []
done = {(r["db"], r["config"], r["seed"]) for r in rows}
splits = load_splits()
for db in ["mitdb", "svdb"]:
    data = prepare(db, splits, "wave_rr")
    for name, cfg in CONFIGS.items():
        for s in SEEDS:
            if (db, name, s) in done:
                continue
            r = train_one(data, s, None, hp={**cfg["hp"], "max_epochs": 40, "patience": 8},
                          aug=cfg["aug"], save=False)
            row = dict(db=db, config=name, seed=s, val_macro_f1=r["best_val_macro_f1"],
                       best_epoch=r["best_epoch"], epochs=r["epochs_run"], time_s=round(r["train_time_s"]),
                       test_macro_f1=r["macro_f1"], test_acc=r["accuracy"],
                       **{f"test_{c}_f1": r[f"{c}_f1"] for c in "NSVF"})
            print(row, flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)
df = pd.DataFrame(rows)
print(df.groupby(["db", "config"])[["val_macro_f1", "best_epoch", "test_macro_f1"]].mean().round(3))
