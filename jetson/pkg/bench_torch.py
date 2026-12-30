import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "common"))
from model import ECGCNN
from tegra import Tegra

OUT = HERE / "results" / "bench"
cfg = json.loads((HERE / "hp.json").read_text())
DUR = cfg.get("bench_duration", 20)
dev = torch.device("cuda")
model = ECGCNN(4, 4, 90)
model.load_state_dict(torch.load(HERE / "results" / "train" / "mitdb" / "model_seed0.pth", map_location="cpu", weights_only=True))
model.to(dev).eval()
with Tegra(OUT / "tegrastats_torch.log", 100) as t, torch.no_grad():
    for b in cfg.get("batches", [1, 16, 64, 256, 1024]):
        name = f"mitdb_pytorch_b{b}"
        h = torch.randn(b, 90, 4).pin_memory()
        time.sleep(3)
        t.mark(f"start {name}")
        t0 = time.time()
        while time.time() - t0 < 2:
            model(h.to(dev, non_blocking=True)).cpu()
        lat, t1 = [], time.time()
        while time.time() - t1 < DUR:
            s = time.perf_counter()
            model(h.to(dev, non_blocking=True)).cpu()
            lat.append((time.perf_counter() - s) * 1000)
        t2 = time.time()
        t.mark(f"end {name}")
        lat = np.array(lat)
        r = dict(name=name, db="mitdb", precision="pytorch_fp32", batch=b, cuda_graph=False, t_start=t0,
                 t_end=t2, qps=len(lat) / (t2 - t1), lat_mean=lat.mean(), lat_median=float(np.median(lat)),
                 lat_p99=float(np.percentile(lat, 99)), lat_min=lat.min(), lat_max=lat.max())
        (OUT / f"{name}.json").write_text(json.dumps({k: float(v) if isinstance(v, np.floating) else v
                                                      for k, v in r.items()}))
        print(name, r["qps"], r["lat_mean"], flush=True)
