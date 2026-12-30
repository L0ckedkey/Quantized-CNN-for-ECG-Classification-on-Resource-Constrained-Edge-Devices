import json
import re
import subprocess
import time
from pathlib import Path

import sys
from tegra import Tegra

HERE = Path(__file__).resolve().parent
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
OUT = HERE / "results" / "bench"
OUT.mkdir(parents=True, exist_ok=True)
cfg = json.loads((HERE / "hp.json").read_text())
BATCHES = cfg.get("batches", [1, 16, 64, 256, 1024])
DUR = cfg.get("bench_duration", 20)
RUNS = [(d, g) for d, g in [("mitdb", False), ("mitdb", True), ("svdb", False)] if d in cfg.get("dbs", ["mitdb", "svdb"])]


def parse(txt):
    g = lambda pat: (float(m.group(1)) if (m := re.search(pat, txt)) else None)
    r = {"qps": g(r"Throughput: ([\d.]+) qps")}
    for name, key in [("Latency", "lat"), ("GPU Compute Time", "gpu"), ("H2D Latency", "h2d"),
                      ("D2H Latency", "d2h")]:
        m = re.search(rf"\] {name}: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, "
                      rf"median = ([\d.]+) ms(.*)", txt)
        if m:
            r.update({f"{key}_min": float(m.group(1)), f"{key}_max": float(m.group(2)),
                      f"{key}_mean": float(m.group(3)), f"{key}_median": float(m.group(4))})
            p = re.search(r"percentile\(99%\) = ([\d.]+) ms", m.group(5))
            if p:
                r[f"{key}_p99"] = float(p.group(1))
    return r


with Tegra(OUT / "tegrastats_bench.log", 100) as t:
    t.mark("idle_start")
    time.sleep(DUR)
    t.mark("idle_end")
    for db, graph in RUNS:
        for prec in ["fp32", "fp16", "int8"]:
            plan = HERE / "results" / "trt" / db / f"seed0_{prec}.plan"
            for b in BATCHES:
                name = f"{db}_{prec}_b{b}{'_graph' if graph else ''}"
                if (OUT / f"{name}.json").exists():
                    continue
                cmd = [TRTEXEC, f"--loadEngine={plan}", f"--shapes=input:{b}x90x4", "--warmUp=2000",
                       f"--duration={DUR}", "--useSpinWait", "--percentile=50,90,99"]
                if graph:
                    cmd.append("--useCudaGraph")
                time.sleep(3)
                t.mark(f"start {name}")
                t0 = time.time()
                txt = subprocess.run(cmd, capture_output=True, text=True).stdout
                t1 = time.time()
                t.mark(f"end {name}")
                (OUT / f"{name}.log").write_text(txt)
                r = dict(name=name, db=db, precision=prec, batch=b, cuda_graph=graph, t_start=t0, t_end=t1,
                         **parse(txt))
                (OUT / f"{name}.json").write_text(json.dumps(r))
                print(name, r.get("qps"), r.get("lat_mean"), flush=True)
(OUT / "done").write_text("1")
