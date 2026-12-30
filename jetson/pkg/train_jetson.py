import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "common"))
from model import ECGCNN
from train_eval import DEVICE, train_one
from tegra import Tegra, load_xy

cfg = json.loads((HERE / "hp.json").read_text())
SEEDS = cfg.get("seeds", [0, 1, 2])
DBS = cfg.get("dbs", ["mitdb", "svdb"])
RES = HERE / "results"
(RES / "onnx").mkdir(parents=True, exist_ok=True)

with Tegra(RES / "tegrastats_idle.log", 100) as t:
    time.sleep(30)

for db in DBS:
    src = HERE / "data" / f"{db}_wave_rr.npz"
    data = {}
    for k in ["train", "val", "test"]:
        data[f"X_{k}"], data[f"y_{k}"] = load_xy(src, k)
    out = RES / "train" / db
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        if (out / f"test_metrics_seed{seed}.json").exists():
            continue
        with Tegra(out / f"tegrastats_train_seed{seed}.log", 500) as t:
            t.mark("train_start")
            r = train_one(data, seed, out, hp=cfg["hp"], aug=cfg["aug"])
            t.mark("train_end")
        print(f"[{db} seed {seed}] acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
              f"epochs={r['epochs_run']} best={r['best_epoch']} time={r['train_time_s']:.0f}s", flush=True)

        model = ECGCNN(4, 4, 90)
        model.load_state_dict(torch.load(out / f"model_seed{seed}.pth", map_location="cpu", weights_only=True))
        model.eval()
        torch.onnx.export(model, torch.zeros(1, 90, 4), RES / "onnx" / f"{db}_seed{seed}.onnx",
                          input_names=["input"], output_names=["logits"], opset_version=17,
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        model.to(DEVICE)
        logits = []
        with torch.no_grad():
            for i in range(0, len(data["X_test"]), 2048):
                logits.append(model(torch.from_numpy(data["X_test"][i:i + 2048]).to(DEVICE)).cpu().numpy())
        np.save(out / f"logits_pytorch_seed{seed}.npy", np.concatenate(logits))
np.save(RES / "train" / "done.npy", np.array([1]))
