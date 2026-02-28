import time
import numpy as np
from contextlib import contextmanager

RECORD_TIME = False
@contextmanager
def record(name: str):
    if RECORD_TIME:
        start = time.perf_counter()
        # ————————————————
        yield
        # ————————————————
        elapsed = time.perf_counter() - start
        print(f"[Timing] {name}: {elapsed*1000:.2f} ms")
    else:
        yield

class FPSMeter:
    def __init__(self, use_cuda_sync=True):
        self.use_cuda_sync = use_cuda_sync
        self.times_ms = []  # 每帧耗时(ms)

    def _sync(self):
        if self.use_cuda_sync:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    @contextmanager
    def frame(self, name="frame"):
        self._sync()
        t0 = time.perf_counter()
        yield
        self._sync()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.times_ms.append(dt_ms)

    def summary(self, warmup=10):
        ts = np.array(self.times_ms, dtype=np.float64)
        if ts.size <= warmup:
            return {"note": "not enough frames"}
        ts = ts[warmup:]  # 去掉前几帧 warmup
        avg_ms = ts.mean()
        avg_fps = 1000.0 / avg_ms
        std_ms = ts.std(ddof=1) if ts.size > 1 else 0.0
        # FPS 分布用“把每帧ms转换成fps”更直观
        fps = 1000.0 / ts
        return {
            "frames": int(ts.size),
            "avg_ms": float(avg_ms),
            "avg_fps": float(avg_fps),
            "std_ms": float(std_ms),
            "min_fps": float(fps.min()),
            "max_fps": float(fps.max()),
            "p5_fps": float(np.percentile(fps, 5)),
            "p50_fps": float(np.percentile(fps, 50)),
            "p95_fps": float(np.percentile(fps, 95)),
        }
