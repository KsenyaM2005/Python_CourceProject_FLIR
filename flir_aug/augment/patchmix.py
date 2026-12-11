import numpy as np
from ..core.utils import _to_u8, _conv2d_same

def patch_mix_alpha(imgA: np.ndarray, imgB: np.ndarray,
                    patch: int, border: int, rng: np.random.Generator,
                    chess: bool = False) -> np.ndarray:
    H, W = imgA.shape[:2]
    out = imgA.astype(np.float32).copy()
    B = imgB.astype(np.float32)
    k = 0
    for y0 in range(0, H, patch):
        for x0 in range(0, W, patch):
            use_B = (k % 2 == 1) if chess else (rng.random() < 0.5)
            y1, x1 = min(y0 + patch, H), min(x0 + patch, W)
            if use_B:
                out[y0:y1, x0:x1] = B[y0:y1, x0:x1]
                b = min(border, patch // 2)
                for i in range(b):
                    a = i / b
                    if y0 + i < H:
                        out[y0+i, x0:x1] = a*B[y0+i, x0:x1] + (1-a)*out[y0+i, x0:x1]
                    if x0 + i < W:
                        out[y0:y1, x0+i] = a*B[y0:y1, x0+i] + (1-a)*out[y0:y1, x0+i]
            k += 1
    return _to_u8(out)