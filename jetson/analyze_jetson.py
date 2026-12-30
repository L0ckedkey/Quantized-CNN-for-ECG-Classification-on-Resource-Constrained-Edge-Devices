import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from train_eval import metrics
from config import CLASSES

import os
R = HERE / os.environ.get("RES_DIR", "results_jetson")
OUT = HERE / "analysis"
OUT.mkdir(exist_ok=True)
DATA = HERE / "pkg" / "data"
DBS = ["mitdb", "svdb"]
SEEDS = [0, 1, 2]
TRIM_START, TRIM_END = 4.0, 1.0


def read_tegra(path):
    rows, marks = [], []
    rx = {k: re.compile(p) for k, p in {
        "vdd_in": r"VDD_IN (\d+)mW", "vdd_cpu_gpu_cv": r"VDD_CPU_GPU_CV (\d+)mW", "vdd_soc": r"VDD_SOC (\d+)mW",
        "gpu_util": r"GR3D_FREQ (\d+)%", "ram_mb": r"RAM (\d+)/"}.items()}
    for line in Path(path).read_text().splitlines():
        ts, _, rest = line.partition(" ")
        if rest.startswith("MARK"):
            marks.append((float(ts), rest[5:].strip()))
            continue
        r = {"t": float(ts)}
        for k, p in rx.items():
            m = p.search(rest)
            r[k] = float(m.group(1)) if m else np.nan
        cpu = re.search(r"CPU \[([^\]]*)\]", rest)
        if cpu:
            u = [float(x.split("%")[0]) for x in cpu.group(1).split(",") if "%" in x]
            r["cpu_util"] = float(np.mean(u)) if u else np.nan
        rows.append(r)
    return pd.DataFrame(rows), marks


def window(df, t0, t1):
    w = df[(df.t >= t0) & (df.t <= t1)]
    return {"P_in_W": w.vdd_in.mean() / 1000, "P_cpu_gpu_cv_W": w.vdd_cpu_gpu_cv.mean() / 1000,
            "P_soc_W": w.vdd_soc.mean() / 1000, "gpu_util_pct": w.gpu_util.mean(),
            "cpu_util_pct": w.cpu_util.mean(), "ram_peak_mb": w.ram_mb.max(), "n_samples": len(w)}


def ms(s):
    s = pd.Series(s).dropna()
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else (f"{s.mean():.3f}" if len(s) else "–")


def md(df, floatfmt=None):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float) and floatfmt:
                v = format(v, floatfmt)
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


rep = ["# Hasil Jetson Orin Nano Super (waveform + RR, split per pasien)", ""]
sysinfo = (R / "system.txt").read_text().strip() if (R / "system.txt").exists() else ""
nvp = (R / "nvpmodel.txt").read_text().strip() if (R / "nvpmodel.txt").exists() else ""
hp = json.loads((HERE / "pkg" / "hp.json").read_text())
rep += ["```", sysinfo, nvp, "jetson_clocks: ON selama semua pengukuran", f"hp: {json.dumps(hp)}", "```", ""]

idle_df, _ = read_tegra(R / "tegrastats_idle.log")
P_IDLE = idle_df.vdd_in.mean() / 1000


acc_rows = []
y_test = {db: np.load(DATA / f"{db}_wave_rr.npz")["y_test"] for db in DBS}
for db in DBS:
    for s in SEEDS:
        ref = R / "train" / db / f"logits_pytorch_seed{s}.npy"
        if not ref.exists():
            continue
        ref_pred = np.load(ref).argmax(1)
        srcs = {"PyTorch FP32": ref}
        for p in ["fp32", "fp16", "int8"]:
            srcs[f"TensorRT {p.upper()}"] = R / "trt" / db / f"logits_seed{s}_{p}.npy"
        for name, f in srcs.items():
            if not f.exists():
                continue
            pred = np.load(f).argmax(1)
            m = metrics(y_test[db], pred)
            m.pop("confusion_matrix")
            acc_rows.append(dict(db=db, seed=s, model=name, agreement_vs_pytorch=float((pred == ref_pred).mean()),
                                 **m))
acc = pd.DataFrame(acc_rows)
acc.to_csv(OUT / "accuracy_per_seed.csv", index=False)

rep += ["## 1. Performa klasifikasi per presisi (test record, mean ± SD 3 seed)", ""]
order = ["PyTorch FP32", "TensorRT FP32", "TensorRT FP16", "TensorRT INT8"]
for db in DBS:
    a = acc[acc.db == db]
    if a.empty:
        continue
    cls = CLASSES if db == "mitdb" else ["N", "S", "V"]
    rows = []
    for mname in order:
        g = a[a.model == mname]
        if g.empty:
            continue
        rows.append({"Model": mname, "Accuracy": ms(g.accuracy), "Balanced acc": ms(g.balanced_accuracy),
                     "Macro F1": ms(g.macro_f1),
                     **{f"F1 {c}": ms(g[f"{c}_f1"]) for c in cls},
                     "Agreement vs PyTorch": ms(g.agreement_vs_pytorch)})
    rep += [f"### {db.upper()}", "", md(pd.DataFrame(rows)), ""]
    if db == "svdb":
        rep += ["SVDB: kelas F hanya 3 beat di test (20 di train), jadi macro F1 SVDB dihitung atas kelas yang ada "
                "di test (termasuk F). Lihat juga F1 N/S/V.", ""]


rep += ["### Selisih per kelas terhadap TensorRT FP32 (rata-rata 3 seed, poin F1)", ""]
drows = []
for db in DBS:
    a = acc[acc.db == db]
    base = a[a.model == "TensorRT FP32"].set_index("seed")
    for mname in ["TensorRT FP16", "TensorRT INT8"]:
        g = a[a.model == mname].set_index("seed")
        if g.empty or base.empty:
            continue
        d = {"db": db, "model": mname}
        for c in ["macro"] + CLASSES:
            col = "macro_f1" if c == "macro" else f"{c}_f1"
            d[f"Δ{c} F1 (pt)"] = f"{((g[col] - base[col]) * 100).mean():+.2f}"
        drows.append(d)
if drows:
    rep += [md(pd.DataFrame(drows)), ""]


blog = []
for db in DBS:
    f = R / "trt" / db / "build_log.jsonl"
    if f.exists():
        blog += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
blog = pd.DataFrame(blog)
blog.to_csv(OUT / "build_log.csv", index=False)
rep += ["## 2. Ukuran model dan waktu build", ""]
srows = []
onnx_f = R / "onnx" / "mitdb_seed0.onnx"
if onnx_f.exists():
    import onnx
    from onnx import numpy_helper
    mo = onnx.load(str(onnx_f))
    n_par = int(sum(np.prod(numpy_helper.to_array(t).shape) for t in mo.graph.initializer))
    srows.append({"Artefak": "ONNX FP32", "Ukuran (KB)": f"{onnx_f.stat().st_size / 1024:.0f}",
                  "Build time (s)": "–", "Catatan": f"{n_par:,} parameter"})
    rep_params = n_par
main = blog[blog.tag.str.fullmatch(r"seed\d_(fp32|fp16|int8)")] if not blog.empty else blog
for p in ["fp32", "fp16", "int8"]:
    g = main[main.precision == p]
    if g.empty:
        continue
    srows.append({"Artefak": f"TensorRT engine {p.upper()}", "Ukuran (KB)": ms(g.engine_bytes / 1024),
                  "Build time (s)": ms(g.build_time_s),
                  "Catatan": "termasuk kalibrasi 2048 beat" if p == "int8" else ""})
if srows:
    rep += [md(pd.DataFrame(srows)), "",
            "Ukuran engine = file .plan yang diserialisasi (bobot + kernel/tactic metadata), jadi tidak turun "
            "persis 2x/4x seperti bobot murni.", ""]


lf = R / "trt" / "mitdb" / "layers_seed0_int8.json"
if lf.exists():
    info = json.loads(lf.read_text())
    lrows = []
    for L in info.get("Layers", []):
        if isinstance(L, dict):
            outs = L.get("Outputs", [])
            fmt = outs[0].get("Format/Datatype", "") if outs else ""
            lrows.append({"Layer": L.get("Name", "")[:60], "Type": L.get("LayerType", ""), "Output": fmt})
    if lrows:
        ldf = pd.DataFrame(lrows)
        ldf.to_csv(OUT / "int8_layer_precision_mitdb_seed0.csv", index=False)
        rep += ["Presisi output per layer engine INT8 (MITDB seed 0) disimpan di "
                "`analysis/int8_layer_precision_mitdb_seed0.csv`.", ""]


rep += ["## 3. Sensitivitas kalibrasi INT8 (model seed 0, 3 random draw dari data train)", ""]
crows = []
for db in DBS:
    ref = R / "train" / db / "logits_pytorch_seed0.npy"
    fp32 = R / "trt" / db / "logits_seed0_fp32.npy"
    if not fp32.exists():
        continue
    fp32_pred = np.load(fp32).argmax(1)
    entries = {("entropy", 2048, 0): R / "trt" / db / "logits_seed0_int8.npy"}
    for f in (R / "trt" / db).glob("logits_seed0_int8_*_n*_d*.npy"):
        m = re.search(r"int8_(\w+?)_n(\d+)_d(\d+)", f.name)
        entries[(m.group(1), int(m.group(2)), int(m.group(3)))] = f
    recs = []
    for (kind, n, d), f in entries.items():
        pred = np.load(f).argmax(1)
        mm = metrics(y_test[db], pred)
        recs.append(dict(kind=kind, n=n, d=d, macro_f1=mm["macro_f1"], acc=mm["accuracy"],
                         S_f1=mm["S_f1"], V_f1=mm["V_f1"], agree=float((pred == fp32_pred).mean())))
    rec = pd.DataFrame(recs)
    rec.assign(db=db).to_csv(OUT / f"calibration_sensitivity_{db}.csv", index=False)
    for (kind, n), g in rec.groupby(["kind", "n"]):
        crows.append({"DB": db, "Calibrator": kind, "N calib": n, "Draws": len(g), "Macro F1": ms(g.macro_f1),
                      "F1 S": ms(g.S_f1), "F1 V": ms(g.V_f1), "Agreement vs FP32": ms(g.agree)})
if crows:
    rep += [md(pd.DataFrame(crows)), ""]


rep += ["## 4. Throughput, latensi, daya, energi per beat (seed 0 engine)", "",
        f"Daya idle board (jetson_clocks ON, 30 s): **{P_IDLE:.2f} W** (VDD_IN). Window daya tiap run = "
        f"[start + {TRIM_START:.0f} s, end − {TRIM_END:.0f} s]. Throughput termasuk copy host↔device. "
        "Energi/beat = P_in / (beat/s); energi dinamis = (P_in − P_idle) / (beat/s).", ""]
bench = []
bdf, _ = read_tegra(R / "bench" / "tegrastats_bench.log") if (R / "bench" / "tegrastats_bench.log").exists() else (None, None)
tdf, _ = read_tegra(R / "bench" / "tegrastats_torch.log") if (R / "bench" / "tegrastats_torch.log").exists() else (None, None)
for f in sorted((R / "bench").glob("*.json")) if (R / "bench").exists() else []:
    r = json.loads(f.read_text())
    src = tdf if r["precision"] == "pytorch_fp32" else bdf
    w = window(src, r["t_start"] + TRIM_START, r["t_end"] - TRIM_END)
    bps = r["qps"] * r["batch"]
    r.update(w, beats_per_s=bps, energy_per_beat_mJ=w["P_in_W"] / bps * 1000,
             dyn_energy_per_beat_mJ=(w["P_in_W"] - P_IDLE) / bps * 1000)
    bench.append(r)
bench = pd.DataFrame(bench)
if not bench.empty:
    bench.to_csv(OUT / "benchmark.csv", index=False)
    nice = {"pytorch_fp32": "PyTorch FP32", "fp32": "TRT FP32", "fp16": "TRT FP16", "int8": "TRT INT8"}
    for label, sel in [("MITDB engine, tanpa CUDA graph (utama)", (bench.db == "mitdb") & (~bench.cuda_graph)),
                       ("MITDB engine, dengan --useCudaGraph", (bench.db == "mitdb") & (bench.cuda_graph)),
                       ("SVDB engine, tanpa CUDA graph", (bench.db == "svdb") & (~bench.cuda_graph))]:
        g = bench[sel].copy()
        if g.empty:
            continue
        g["ord"] = g.precision.map({"pytorch_fp32": 0, "fp32": 1, "fp16": 2, "int8": 3})
        g = g.sort_values(["batch", "ord"])
        t = pd.DataFrame({"Batch": g.batch, "Engine": g.precision.map(nice),
                          "Beat/s": g.beats_per_s.map(lambda v: f"{v:,.0f}"),
                          "Latency mean (ms)": g.lat_mean.map(lambda v: f"{v:.3f}"),
                          "Latency p99 (ms)": g.get("lat_p99", pd.Series(np.nan, index=g.index)).map(
                              lambda v: f"{v:.3f}" if pd.notna(v) else "–"),
                          "GPU compute (ms)": g.get("gpu_mean", pd.Series(np.nan, index=g.index)).map(
                              lambda v: f"{v:.3f}" if pd.notna(v) else "–"),
                          "P_in (W)": g.P_in_W.map(lambda v: f"{v:.2f}"),
                          "GPU util (%)": g.gpu_util_pct.map(lambda v: f"{v:.0f}"),
                          "Energi/beat (mJ)": g.energy_per_beat_mJ.map(lambda v: f"{v:.4f}"),
                          "Energi dinamis/beat (mJ)": g.dyn_energy_per_beat_mJ.map(lambda v: f"{v:.4f}")})
        rep += [f"### {label}", "", md(t), ""]


rep += ["## 5. Training di Jetson (PyTorch, GPU)", ""]
trows = []
for db in DBS:
    for s in SEEDS:
        mf = R / "train" / db / f"test_metrics_seed{s}.json"
        tf = R / "train" / db / f"tegrastats_train_seed{s}.log"
        if not mf.exists() or not tf.exists():
            continue
        m = json.loads(mf.read_text())
        df, marks = read_tegra(tf)
        t0 = next(t for t, l in marks if l == "train_start")
        t1 = next(t for t, l in marks if l == "train_end")
        w = window(df, t0, t1)
        energy_kj = w["P_in_W"] * (t1 - t0) / 1000
        trows.append({"DB": db, "Seed": s, "Epochs (best)": f"{m['epochs_run']} ({m['best_epoch']})",
                      "Waktu train (s)": round(m["train_time_s"]), "s/epoch": round(m["train_time_s"] / m["epochs_run"], 1),
                      "P_in (W)": round(w["P_in_W"], 2), "GPU util (%)": round(w["gpu_util_pct"]),
                      "CPU util (%)": round(w["cpu_util_pct"]), "RAM puncak (MB)": int(w["ram_peak_mb"]),
                      "Energi (kJ)": round(energy_kj, 2)})
if trows:
    tr = pd.DataFrame(trows)
    tr.to_csv(OUT / "training_resources.csv", index=False)
    rep += [md(tr), "", "Waktu = loop training (termasuk evaluasi validasi tiap epoch), tanpa loading data.", ""]

(HERE / "JETSON_RESULTS.md").write_text("\n".join(rep), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(rep))
