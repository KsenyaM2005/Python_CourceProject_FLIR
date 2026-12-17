import numpy as np
import matplotlib.pyplot as plt

from ..core.utils import _to_u8, _conv2d_same


def patch_mix_alpha(imgA, imgB, p1, p2, border, rng, chess=False, prob=0.5):
    H, W = imgA.shape[:2]
    A = imgA.astype(np.float32)
    B = imgB.astype(np.float32)
    out = A.copy()
    is_gray = (A.ndim == 2)

    for row, y0 in enumerate(range(0, H, p1)):
        for col, x0 in enumerate(range(0, W, p2)):
            use_B = ((row + col) % 2 == 1) if chess else (rng.random() < prob)
            if not use_B:
                continue

            y1, x1 = min(y0 + p1, H), min(x0 + p2, W)
            h, w = y1 - y0, x1 - x0
            b = min(border, p1 // 2, p2 // 2, h // 2, w // 2)

            if b <= 0:
                out[y0:y1, x0:x1] = B[y0:y1, x0:x1]
            else:
                yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
                xx = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
                d = np.minimum(yy, xx).astype(np.float32)
                a = np.clip(d / b, 0.0, 1.0)
                if not is_gray:
                    a = a[..., None]
                out[y0:y1, x0:x1] = a * B[y0:y1, x0:x1] + (1.0 - a) * A[y0:y1, x0:x1]

    return np.clip(out, 0, 255).astype(np.uint8)


# def check_mix(A, B, out, label=""):
#     print(f"=== Проверка: {label} ===")
#     print("A   :", A.shape,   A.dtype,   A.min(),   A.max())
#     print("B   :", B.shape,   B.dtype,   B.min(),   B.max())
#     print("out :", out.shape, out.dtype, out.min(), out.max())
#
#     # доля пикселей / средняя разница, где out отличается от A и B
#     diff_A = np.abs(out.astype(int) - A.astype(int)).mean()
#     diff_B = np.abs(out.astype(int) - B.astype(int)).mean()
#     print(f"mean|out-A| = {diff_A:.2f}   mean|out-B| = {diff_B:.2f}")
#
#     # Дополнительно: точная доля пикселей, полностью совпадающих с A и с B
#     exact_A = np.all(out == A, axis=-1).mean() if out.ndim == 3 else (out == A).mean()
#     exact_B = np.all(out == B, axis=-1).mean() if out.ndim == 3 else (out == B).mean()
#     print(f"exact == A  = {exact_A:.1%}   exact == B  = {exact_B:.1%}   (остальное — α-переход)\n")
#
#
# # --- 1. Подготовка изображений (512x512) ---
# H, W = 512, 512
# y, x = np.ogrid[:H, :W]
#
# imgA = np.zeros((H, W, 3), dtype=np.uint8)
# imgA[..., 0] = (x / W * 255).astype(np.uint8)
# imgA[..., 2] = 180
#
# imgB = np.zeros((H, W, 3), dtype=np.uint8)
# imgB[..., 1] = (y / H * 255).astype(np.uint8)
# imgB[..., 0] = ((np.sin(x / 15) + 1) * 127).astype(np.uint8)
#
#
# # --- 2. Запуск и диагностика ---
# rng = np.random.default_rng(42)
# p1 = int(rng.integers(48, 129))
# p2 = int(rng.integers(48, 129))
# border = min(p1, p2) // 3
#
# res_chess = patch_mix_alpha(imgA, imgB, p1, p2, border, rng, chess=True)
# check_mix(imgA, imgB, res_chess, label=f"Шахматный (p1={p1}, p2={p2}, border={border})")
#
# res_random = patch_mix_alpha(imgA, imgB, p1, p2, border, rng, chess=False, prob=0.5)
# check_mix(imgA, imgB, res_random, label=f"Случайный (p1={p1}, p2={p2}, border={border})")
#
#
# # --- 3. Визуализация ---
# fig, axes = plt.subplots(2, 2, figsize=(10, 10))
# axes[0, 0].imshow(imgA);       axes[0, 0].set_title("Исходное A")
# axes[0, 1].imshow(imgB);       axes[0, 1].set_title("Исходное B")
# axes[1, 0].imshow(res_chess);  axes[1, 0].set_title(f"Шахматный ({p1}x{p2}, b={border})")
# axes[1, 1].imshow(res_random); axes[1, 1].set_title(f"Случайный ({p1}x{p2}, b={border})")
#
# for ax in axes.flat:
#     ax.axis("off")
#
# plt.tight_layout()
# plt.show()