import math
import numpy as np
from ..core.utils import _to_u8, _conv2d_same, gaussian_kernel

class MeanFilter:
    def __init__(self, k): self.k = k
    def describe(self): return {"name": "MeanFilter", "k": self.k}
    def __call__(self, img):
        ker = np.ones((self.k, self.k), np.float32) / (self.k * self.k)
        if img.ndim == 3:
            return _to_u8(np.stack([_conv2d_same(img[..., c], ker)
                                    for c in range(img.shape[-1])], -1))
        return _to_u8(_conv2d_same(img, ker))

class GaussianFilter:
    def __init__(self, sigma, k=None):
        self.sigma = sigma
        self.k = k or int(2 * math.ceil(2 * sigma) + 1)
    def describe(self): return {"name": "GaussianFilter",
                                "sigma": self.sigma, "k": self.k}
    def __call__(self, img):
        ker = gaussian_kernel(self.k, self.sigma)
        if img.ndim == 3:
            return _to_u8(np.stack([_conv2d_same(img[..., c], ker)
                                    for c in range(img.shape[-1])], -1))
        return _to_u8(_conv2d_same(img, ker))

class MedianFilter:
    def __init__(self, k): self.k = k
    def describe(self): return {"name": "MedianFilter", "k": self.k}
    def __call__(self, img):
        k = self.k; ph = k // 2
        pad = np.pad(img, ((ph, ph), (ph, ph)) + ((0, 0),) * (img.ndim - 2),
                     mode="edge")
        H, W = img.shape[:2]
        wins = np.stack([pad[i:i+H, j:j+W] for i in range(k) for j in range(k)],
                        axis=2)
        return np.median(wins, axis=2).astype(np.uint8)