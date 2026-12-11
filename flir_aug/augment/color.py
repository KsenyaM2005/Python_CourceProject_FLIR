import numpy as np
from ..core.utils import _to_u8
from .histogram import stat_color_correction

def rgb2gray(rgb):
    return _to_u8(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114]))

def otsu_binary(gray: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size; sum_all = np.dot(np.arange(256), hist)
    sumB = wB = 0; best_t = 0; best_var = -1
    for t in range(256):
        wB += hist[t]
        if wB == 0: continue
        wF = total - wB
        if wF == 0: break
        sumB += t * hist[t]
        mB, mF = sumB / wB, (sum_all - sumB) / wF
        v = wB * wF * (mB - mF) ** 2
        if v > best_var: best_var, best_t = v, t
    return ((gray > best_t) * 255).astype(np.uint8)

class ColorRestorer:
    def __init__(self, ref_mean, ref_std):
        self.ref_mean = np.asarray(ref_mean, np.float32)
        self.ref_std  = np.asarray(ref_std,  np.float32)
    def describe(self):
        return {"name": "ColorRestorer",
                "ref_mean": self.ref_mean.tolist(),
                "ref_std":  self.ref_std.tolist()}
    def __call__(self, rgb):
        return stat_color_correction(rgb, self.ref_mean, self.ref_std)