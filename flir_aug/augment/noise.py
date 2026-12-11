import numpy as np
from ..core.utils import _to_u8

class GaussianNoise:
    def __init__(self, sigma_rgb: float, sigma_ir_pct: float):
        self.sigma_rgb, self.sigma_ir_pct = sigma_rgb, sigma_ir_pct
    def describe(self):
        return {"name": "GaussianNoise",
                "sigma_rgb": self.sigma_rgb, "sigma_ir_pct": self.sigma_ir_pct}
    def __call__(self, img, rng, ir=False):
        sigma = (self.sigma_ir_pct / 100.0) * 255.0 if ir else self.sigma_rgb
        return _to_u8(img.astype(np.float32) + rng.normal(0, sigma, img.shape))

class RayleighNoise:
    def __init__(self, scale): self.scale = scale
    def describe(self): return {"name": "RayleighNoise", "scale": self.scale}
    def __call__(self, img, rng, ir=False):
        n = rng.rayleigh(self.scale, size=img.shape) - self.scale
        return _to_u8(img.astype(np.float32) + n)

class ExponentialNoise:
    def __init__(self, scale): self.scale = scale
    def describe(self): return {"name": "ExponentialNoise", "scale": self.scale}
    def __call__(self, img, rng, ir=False):
        n = rng.exponential(self.scale, size=img.shape) - self.scale
        return _to_u8(img.astype(np.float32) + n)