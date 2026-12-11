import numpy as np
from ..core.utils import _to_u8, _conv2d_same
from .denoise import GaussianFilter

SOBEL_X  = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SOBEL_Y  = SOBEL_X.T.copy()
PREW_X   = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
PREW_Y   = PREW_X.T.copy()

def sobel(g):   return _conv2d_same(g, SOBEL_X), _conv2d_same(g, SOBEL_Y)
def prewitt(g): return _conv2d_same(g, PREW_X),  _conv2d_same(g, PREW_Y)
def grad_mag(gx, gy): return np.hypot(gx, gy)

def unsharp_mask(gray, k=0.5, sigma=1.0):
    blurred = GaussianFilter(sigma)(gray)
    return _to_u8(gray.astype(np.float32) + k * (gray - blurred))