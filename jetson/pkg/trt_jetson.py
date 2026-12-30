import json
import sys
import time
from pathlib import Path

import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tegra import load_xy

cfg = json.loads((HERE / "hp.json").read_text())
SEEDS, DBS = cfg.get("seeds", [0, 1, 2]), cfg.get("dbs", ["mitdb", "svdb"])
LOG = trt.Logger(trt.Logger.WARNING)
L, C, MAXB, CALIB_B = 90, 4, 2048, 64
MAIN_CALIB = 2048
RES = HERE / "results"


def make_calibrator(kind, X, cache):
    base = trt.IInt8EntropyCalibrator2 if kind == "entropy" else trt.IInt8MinMaxCalibrator

    class Calib(base):
        def __init__(self):
            base.__init__(self)
            self.i, self.d = 0, cuda.mem_alloc(CALIB_B * L * C * 4)

        def get_batch_size(self):
            return CALIB_B

        def get_batch(self, names):
            if self.i + CALIB_B > len(X):
                return None
            cuda.memcpy_htod(self.d, np.ascontiguousarray(X[self.i:self.i + CALIB_B]))
            self.i += CALIB_B
            return [int(self.d)]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, c):
            Path(cache).write_bytes(bytes(c))
    return Calib()


def build(onnx_path, precision, plan_path, calib=None):
    builder = trt.Builder(LOG)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, LOG)
    assert parser.parse(Path(onnx_path).read_bytes()), parser.get_error(0)
    conf = builder.create_builder_config()
    conf.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    conf.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    prof = builder.create_optimization_profile()
    prof.set_shape("input", (1, L, C), (256, L, C), (MAXB, L, C))
    conf.add_optimization_profile(prof)
    if precision in ("fp16", "int8"):
        conf.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        conf.set_flag(trt.BuilderFlag.INT8)
        cprof = builder.create_optimization_profile()
        cprof.set_shape("input", (CALIB_B, L, C), (CALIB_B, L, C), (CALIB_B, L, C))
        conf.set_calibration_profile(cprof)
        conf.int8_calibrator = calib
    t0 = time.time()
    plan = builder.build_serialized_network(net, conf)
    bt = time.time() - t0
    assert plan is not None, f"build failed {plan_path}"
    Path(plan_path).write_bytes(bytes(plan))
    return bt


def infer(plan_path, X):
    rt = trt.Runtime(LOG)
    eng = rt.deserialize_cuda_engine(Path(plan_path).read_bytes())
    ctx = eng.create_execution_context()
    insp = eng.create_engine_inspector()
    layers = insp.get_engine_information(trt.LayerInformationFormat.JSON)
    stream = cuda.Stream()
    d_in, d_out = cuda.mem_alloc(MAXB * L * C * 4), cuda.mem_alloc(MAXB * 4 * 4)
    ctx.set_tensor_address("input", int(d_in))
    ctx.set_tensor_address("logits", int(d_out))
    out = []
    for i in range(0, len(X), MAXB):
        xb = np.ascontiguousarray(X[i:i + MAXB])
        ctx.set_input_shape("input", xb.shape)
        h_out = np.empty((len(xb), 4), dtype=np.float32)
        cuda.memcpy_htod_async(d_in, xb, stream)
        ctx.execute_async_v3(stream.handle)
        cuda.memcpy_dtoh_async(h_out, d_out, stream)
        stream.synchronize()
        out.append(h_out)
    return np.concatenate(out), layers


def run_one(db, seed, tag, precision, X_test, y_test, rows, out, calib_X=None, kind=None):
    plan = out / f"{tag}.plan"
    if (out / f"logits_{tag}.npy").exists():
        return
    calib = None
    if precision == "int8":
        calib = make_calibrator(kind, calib_X, out / f"{tag}.calib")
    bt = build(HERE / "results" / "onnx" / f"{db}_seed{seed}.onnx", precision, plan, calib)
    logits, layers = infer(plan, X_test)
    np.save(out / f"logits_{tag}.npy", logits)
    (out / f"layers_{tag}.json").write_text(layers)
    acc = float((logits.argmax(1) == y_test).mean())
    row = dict(db=db, seed=seed, tag=tag, precision=precision, calib_kind=kind,
               calib_n=None if calib_X is None else len(calib_X), build_time_s=round(bt, 2),
               engine_bytes=plan.stat().st_size, acc=round(acc, 5))
    print(row, flush=True)
    rows.append(row)
    with open(out / "build_log.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


for db in DBS:
    src = HERE / "data" / f"{db}_wave_rr.npz"
    X_tr, _ = load_xy(src, "train")
    X_te, y_te = load_xy(src, "test")
    out = RES / "trt" / db
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def draw(n, d):
        idx = np.random.default_rng(1000 + d).choice(len(X_tr), n, replace=False)
        return X_tr[np.sort(idx)]

    for seed in SEEDS:
        for p in ["fp32", "fp16"]:
            run_one(db, seed, f"seed{seed}_{p}", p, X_te, y_te, rows, out)
        run_one(db, seed, f"seed{seed}_int8", "int8", X_te, y_te, rows, out,
                calib_X=draw(MAIN_CALIB, 0), kind="entropy")

    for kind in (["entropy", "minmax"] if cfg.get("sensitivity", True) else []):
        sizes = [128, 512, 2048, 8192] if kind == "entropy" else [2048]
        for n in sizes:
            for d in [0, 1, 2]:
                if kind == "entropy" and n == MAIN_CALIB and d == 0:
                    continue
                run_one(db, 0, f"seed0_int8_{kind}_n{n}_d{d}", "int8", X_te, y_te, rows, out,
                        calib_X=draw(n, d), kind=kind)
(RES / "trt" / "done").write_text("1")
