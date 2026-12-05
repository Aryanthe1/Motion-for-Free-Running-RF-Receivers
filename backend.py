"""Array backend: GPU (CuPy) if available, else NumPy. Override with CPSFM_DEVICE=cpu|gpu."""
import os, numpy as np

DEVICE = os.environ.get("CPSFM_DEVICE", "auto")
xp, GPU = np, False
if DEVICE != "cpu":
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        xp, GPU = cupy, True
    except Exception:
        if DEVICE == "gpu":
            raise

def use(device):
    """Switch backend at runtime (benchmarks and cross-device tests)."""
    global xp, GPU
    if device == "gpu":
        import cupy
        xp, GPU = cupy, True
    else:
        xp, GPU = np, False

def fft():    return xp.fft
def linalg(): return xp.linalg                       # batched over leading axes on both backends
def rng(seed): return xp.random.default_rng(seed)    # streams differ between NumPy and CuPy
def asnumpy(a): return a.get() if hasattr(a, "get") else np.asarray(a)

def sync():
    if GPU: xp.cuda.runtime.deviceSynchronize()

def free_bytes():
    if not GPU: return 2 * 1024**3                    # fixed host budget
    return xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes()

def chunks(total, bytes_per_item, frac=0.5):
    """Yield batch sizes that fit in a fraction of free memory."""
    size = max(1, int(free_bytes() * frac / bytes_per_item))
    for i in range(0, total, size):
        yield min(size, total - i)
