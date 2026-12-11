import numpy as np
from ..core.utils import _to_u8

class GammaExposure:
    def __init__(self, gamma=1.0, exposure=1.0):
        self.gamma, self.exposure = gamma, exposure
    def describe(self):
        return {"name": "GammaExposure",
                "gamma": self.gamma, "exposure": self.exposure}
    def __call__(self, img):
        x = img.astype(np.float32) / 255.0
        x = np.power(x, self.gamma) * self.exposure
        return _to_u8(x * 255.0)