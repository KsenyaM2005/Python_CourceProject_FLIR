import numpy as np
from ..core.utils import _to_u8
from .yiq import rgb2yiq, yiq2rgb


def _eq_channel(ch: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(ch, bins=256, range=(0, 256))
    cdf = hist.cumsum()
    mask = cdf > 0
    if not mask.any():
        return ch
    cdf_min = cdf[mask].min()
    total = cdf[-1]
    if total == cdf_min:
        return ch
    lut = ((cdf - cdf_min) * 255 / (total - cdf_min)).clip(0, 255).astype(np.uint8)
    return lut[ch]


def equalize_rgb_y(rgb: np.ndarray) -> np.ndarray:
    yiq = rgb2yiq(rgb)
    yiq[..., 0] = _eq_channel(yiq[..., 0].astype(np.uint8)).astype(np.float32)
    return yiq2rgb(yiq)


def equalize_ir(ir: np.ndarray) -> np.ndarray:
    return _eq_channel(ir if ir.ndim == 2 else ir[..., 0])[..., None]


def stat_color_correction(img: np.ndarray, ref_mean, ref_std) -> np.ndarray:
    src = img.astype(np.float32)
    m = src.reshape(-1, src.shape[-1]).mean(0)
    s = src.reshape(-1, src.shape[-1]).std(0) + 1e-6
    return _to_u8((src - m) / s * ref_std + ref_mean)