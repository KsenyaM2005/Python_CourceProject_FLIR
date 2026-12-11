import math
import numpy as np
from ..core.utils import _to_u8, _conv2d_same


def _fog(img, beta):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W / 2, H / 2
    d = np.sqrt((xx-cx)**2 + (yy-cy)**2) / math.sqrt(cx**2 + cy**2)
    trans = np.exp(-beta * d)
    if img.ndim == 3: trans = trans[..., None]
    A = 220.0
    return _to_u8(img.astype(np.float32) * trans + A * (1 - trans))

def _rain(img, rng, angle_deg=15, length=25, num=300):
    out = img.astype(np.float32).copy()
    H, W = img.shape[:2]
    a = math.radians(angle_deg)
    dx, dy = math.sin(a) * length, math.cos(a) * length
    for _ in range(num):
        x, y = rng.integers(0, W), rng.integers(0, H)
        for t in np.linspace(0, 1, int(length)):
            xi, yi = int(x + dx*t), int(y + dy*t)
            if 0 <= xi < W and 0 <= yi < H:
                out[yi, xi] = np.clip(out[yi, xi] + 60, 0, 255)
    return _to_u8(out)

def _motion_blur(img, k):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    if img.ndim == 3:
        return _to_u8(np.stack([_conv2d_same(img[..., c], ker)
                                for c in range(img.shape[-1])], -1))
    return _to_u8(_conv2d_same(img, ker))

def _defocus_blur(img, k):
    yy, xx = np.mgrid[0:k, 0:k]
    r = (k - 1) / 2
    disk = (((xx - r)**2 + (yy - r)**2) <= r**2).astype(np.float32)
    ker = disk / disk.sum()
    if img.ndim == 3:
        return _to_u8(np.stack([_conv2d_same(img[..., c], ker)
                                for c in range(img.shape[-1])], -1))
    return _to_u8(_conv2d_same(img, ker))

def _headlight_glare(img, rng):
    H, W = img.shape[:2]
    out = img.astype(np.float32).copy()
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(rng.integers(1, 3)):
        cx, cy = rng.integers(0, W), rng.integers(0, H)
        r = rng.integers(20, 80)
        halo = np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2 * r**2))
        if out.ndim == 3: halo = halo[..., None]
        out += halo * rng.uniform(80, 150)
    return _to_u8(out)

def _vignette(img):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt((xx - W/2)**2 + (yy - H/2)**2) / math.sqrt((W/2)**2 + (H/2)**2)
    v = np.clip(1 - 0.5 * d**2, 0, 1)
    if img.ndim == 3: v = v[..., None]
    return _to_u8(img.astype(np.float32) * v)

class WeatherOptics:
    def __init__(self, fog_beta=1.5, rain_angle=15, rain_len=25,
                 motion_k=11, defocus_k=9, glare=True, vignette=True):
        self.fog_beta = fog_beta; self.rain_angle = rain_angle
        self.rain_len = rain_len; self.motion_k = motion_k
        self.defocus_k = defocus_k; self.glare = glare
        self.vignette = vignette
    def describe(self):
        return {"name": "WeatherOptics",
                "fog_beta": self.fog_beta, "rain_angle": self.rain_angle,
                "rain_len": self.rain_len, "motion_k": self.motion_k,
                "defocus_k": self.defocus_k}
    def __call__(self, img, rng):
        x = _fog(img, self.fog_beta)
        x = _rain(x, rng, self.rain_angle, self.rain_len)
        x = _motion_blur(x, self.motion_k)
        x = _defocus_blur(x, self.defocus_k)
        if self.glare:    x = _headlight_glare(x, rng)
        if self.vignette: x = _vignette(x)
        return x