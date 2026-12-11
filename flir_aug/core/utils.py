import numpy as np

def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x), 0, 255).astype(np.uint8)

def _conv2d_same(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    pad = np.pad(img.astype(np.float32),
                 ((ph, ph), (pw, pw)) + ((0, 0),) * (img.ndim - 2),
                 mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * pad[i:i+img.shape[0], j:j+img.shape[1]]
    return out

def gaussian_kernel(k: int, sigma: float) -> np.ndarray:
    ax = np.arange(k) - (k - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return (g / g.sum()).astype(np.float32)