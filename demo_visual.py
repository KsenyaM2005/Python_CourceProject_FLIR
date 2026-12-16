"""Демонстрация: сохраняет картинки до/после и рамки для защиты."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from flir_aug.main import run_pipeline, DEFAULT_CONFIG, CLASSES
from flir_aug.io_utils.loader import load_pair

OUT = Path("out/demo_png"); OUT.mkdir(exist_ok=True)



def draw_boxes(img: np.ndarray, boxes, color=(0, 255, 0)) -> Image.Image:
    """Рисует рамки на RGB-копии (или на сером для ИК)."""
    if img.ndim == 2:
        pil = Image.fromarray(img).convert("RGB")
    else:
        pil = Image.fromarray(img).copy()
    d = ImageDraw.Draw(pil)
    for b in boxes:
        d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=3)
    return pil



def save(img: np.ndarray, name: str):
    if img.ndim == 2:
        Image.fromarray(img).save(OUT / name)
    else:
        Image.fromarray(img).save(OUT / name)



def main():
    pair = load_pair("data/flir_08864.json", seed=6)

    save(pair.rgb, "00_orig_rgb.png")
    save(pair.ir[..., 0] if pair.ir.ndim == 3 else pair.ir, "00_orig_ir.png")
    draw_boxes(pair.rgb, [b for b in pair.boxes if b.modality == "rgb"]) \
        .save(OUT / "00_orig_rgb_boxes.png")

    presets = {
        "noise":       {"only": [1, 2, 3]},
        "denoise":     {"only": [1, 4]},
        "color":       {"only": [7, 9, 11]},
        "gradients":   {"only": [12]},
        "patchmix":    {"only": [13]},
        "geometry":    {"only": [14]},
        "gamma_exp":   {"only": [15]},
        "weather":     {"only": [16]},
        "all":         {},
    }
    for tag, kw in presets.items():
        res = run_pipeline(
            load_pair("data/flir_08864.json", seed=6),
            DEFAULT_CONFIG, seed=6, out_dir=None, **kw,
        )
        p = res["pair"]
        save(p.rgb, f"{tag}_rgb.png")
        save(p.ir[..., 0] if p.ir.ndim == 3 else p.ir, f"{tag}_ir.png")
        draw_boxes(p.rgb, [b for b in p.boxes if b.modality == "rgb"]) \
            .save(OUT / f"{tag}_rgb_boxes.png")
        print(f"[{tag}] boxes: {len(p.boxes)}")



if __name__ == "__main__":
    main()