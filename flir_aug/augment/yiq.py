import numpy as np
from ..core.utils import _to_u8

M_RGB2YIQ = np.array([[0.299,  0.587,  0.114],
                      [0.596, -0.274, -0.322],
                      [0.211, -0.523,  0.312]], dtype=np.float32)
M_YIQ2RGB = np.linalg.inv(M_RGB2YIQ).astype(np.float32)

def rgb2yiq(rgb): return rgb.astype(np.float32) @ M_RGB2YIQ.T
def yiq2rgb(yiq): return _to_u8(yiq @ M_YIQ2RGB.T)

class YIQAugment:
    def __init__(self, dY=0.0, sY=1.0, sI=1.0, sQ=1.0):
        self.dY, self.sY, self.sI, self.sQ = dY, sY, sI, sQ
    def describe(self):
        return {"name": "YIQAugment", "dY": self.dY,
                "sY": self.sY, "sI": self.sI, "sQ": self.sQ}
    def __call__(self, rgb):
        yiq = rgb2yiq(rgb)
        yiq[..., 0] = yiq[..., 0] * self.sY + self.dY
        yiq[..., 1] *= self.sI
        yiq[..., 2] *= self.sQ
        return yiq2rgb(yiq)