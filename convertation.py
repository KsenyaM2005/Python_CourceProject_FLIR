import numpy as np
from PIL import Image
import os

for i in range(8864, 8884+1):
    number = str(i)
    # Укажите пути к скачанным картинкам (пример)
    rgb_path = "flir_align/visible/test/FLIR_0" + number + ".jpeg"  # путь к RGB
    ir_path  = "flir_align/thermal/test/FLIR_0" + number + ".jpeg" # путь к ИК

    # Конвертация RGB
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    np.save("data/flir_0" + number + "_rgb.npy", rgb)

    # Конвертация IR (ИК обычно в оттенках серого)
    ir = np.array(Image.open(ir_path).convert("L"))[..., None]
    np.save("data/flir_0" + number + "_ir.npy", ir)

    print("Сохранено:", rgb.shape, ir.shape)


combined = [2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 16, 16, 18, 19, 21, 22, 24, 25, 26, 30]
for i in combined:
    length = 5
    number = f"{i:0{length}d}"
    # Укажите пути к скачанным картинкам (пример)
    rgb_path = "flir_align/visible/train/FLIR_" + number + ".jpeg"  # путь к RGB
    ir_path  = "flir_align/thermal/train/FLIR_" + number + ".jpeg" # путь к ИК

    # Конвертация RGB
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    np.save("data/flir_" + number + "_rgb.npy", rgb)

    # Конвертация IR (ИК обычно в оттенках серого)
    ir = np.array(Image.open(ir_path).convert("L"))[..., None]
    np.save("data/flir_" + number + "_ir.npy", ir)

    print("Сохранено:", rgb.shape, ir.shape)