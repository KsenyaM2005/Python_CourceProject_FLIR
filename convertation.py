import numpy as np
from PIL import Image
import os

# Укажите пути к скачанным картинкам (пример)
rgb_path = "flir_align/visible/test/FLIR_08864.jpeg"  # путь к RGB
ir_path  = "flir_align/thermal/test/FLIR_08864.jpeg" # путь к ИК

# Конвертация RGB
rgb = np.array(Image.open(rgb_path).convert("RGB"))
np.save("data/flir_08864_rgb.npy", rgb)

# Конвертация IR (ИК обычно в оттенках серого)
ir = np.array(Image.open(ir_path).convert("L"))[..., None]
np.save("data/flir_08864_ir.npy", ir)

print("Сохранено:", rgb.shape, ir.shape)