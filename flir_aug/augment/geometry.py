import math
import numpy as np
from ..core.canonical import Box, Pair
from ..core.utils import _to_u8

def _affine_matrix(angle=0.0, scale=1.0, tx=0.0, ty=0.0, shear=0.0,
                   flip_h=False, flip_v=False, cx=0.0, cy=0.0) -> np.ndarray:
    a = math.radians(angle)
    R = np.array([[math.cos(a), -math.sin(a), 0],
                  [math.sin(a),  math.cos(a), 0],
                  [0, 0, 1]], np.float32)
    S  = np.diag([scale, scale, 1]).astype(np.float32)
    Sh = np.array([[1, shear, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float32)
    T2 = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1]], np.float32)
    F  = np.diag([-1 if flip_h else 1, -1 if flip_v else 1, 1]).astype(np.float32)
    return T2 @ Sh @ S @ R @ F @ T1

def _warp_boxes(boxes, M, W, H, min_vis=0.3):
    out = []
    for b in boxes:
        pts = np.array([[b.x1, b.y1, 1], [b.x2, b.y1, 1],
                        [b.x1, b.y2, 1], [b.x2, b.y2, 1]], np.float32)
        t = (M @ pts.T).T[..., :2]
        nb = Box(b.pair_id, b.modality,
                 t[:, 0].min(), t[:, 1].min(),
                 t[:, 0].max(), t[:, 1].max(),
                 b.cls, b.occluded, b.truncated)
        if nb.is_degenerate(W, H, min_vis):
            continue
        out.append(nb.clip(W, H))
    return out

def warp_pair(pair: Pair, M: np.ndarray,
              forbid_reflection_classes=("car",)) -> Pair:
    H, W = pair.shape
    Minv = np.linalg.inv(M)
    ys, xs = np.mgrid[0:H, 0:W]
    ones = np.ones_like(xs)
    coords = np.stack([xs, ys, ones], -1).reshape(-1, 3).T
    src = (Minv @ coords)[:2].T.reshape(H, W, 2)
    sx = np.clip(src[..., 0], 0, W - 1)
    sy = np.clip(src[..., 1], 0, H - 1)
    xi, yi = np.floor(sx).astype(int), np.floor(sy).astype(int)
    xf, yf = sx - xi, sy - yi

    def bilinear(img):
        xf_ = xf[..., None] if img.ndim == 3 else xf
        yf_ = yf[..., None] if img.ndim == 3 else yf
        p00 = img[yi, xi]; p10 = img[yi, np.clip(xi+1, 0, W-1)]
        p01 = img[np.clip(yi+1, 0, H-1), xi]
        p11 = img[np.clip(yi+1, 0, H-1), np.clip(xi+1, 0, W-1)]
        return _to_u8(p00*(1-xf_)*(1-yf_) + p10*xf_*(1-yf_) +
                      p01*(1-xf_)*yf_ + p11*xf_*yf_)

    allowed, forbidden = [], []
    for b in pair.boxes:
        (forbidden if b.cls in forbid_reflection_classes else allowed).append(b)
    new_boxes = _warp_boxes(allowed, M, W, H) + forbidden
    return Pair(pair.pair_id, bilinear(pair.rgb), bilinear(pair.ir), new_boxes)