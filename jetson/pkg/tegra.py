import subprocess
import threading
import time


class Tegra:
    def __init__(self, path, interval_ms=100):
        self.path, self.interval = path, interval_ms
        self.lock = threading.Lock()

    def __enter__(self):
        self.f = open(self.path, "w")
        self.p = subprocess.Popen(["tegrastats", "--interval", str(self.interval)],
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.t = threading.Thread(target=self._pump, daemon=True)
        self.t.start()
        return self

    def _pump(self):
        for line in self.p.stdout:
            with self.lock:
                self.f.write(f"{time.time():.3f} {line}")
                self.f.flush()

    def mark(self, label):
        with self.lock:
            self.f.write(f"{time.time():.3f} MARK {label}\n")
            self.f.flush()

    def __exit__(self, *a):
        self.p.terminate()
        self.p.wait()
        self.t.join(timeout=3)
        self.f.close()


def load_xy(path, split):
    import numpy as np
    z = np.load(path)
    w, r = z[f"wave_{split}"], z[f"rr_{split}"]
    X = np.concatenate([w[:, :, None], np.repeat(r[:, None, :], w.shape[1], axis=1)], axis=2)
    return np.ascontiguousarray(X, dtype=np.float32), z[f"y_{split}"].astype(np.int64)
