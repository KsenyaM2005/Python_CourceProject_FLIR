import json
from pathlib import Path
import numpy as np
from ..core.canonical import Pair
from .export import import_flir_json

def load_pair(json_path: str, seed: int = 0) -> Pair:
    """Загрузка пары из FLIR JSON + *_rgb.npy / *_ir.npy.
       Для PNG/JPG — раскомментируйте cv2.imread."""
    path = Path(json_path)
    data = json.loads(path.read_text("utf-8"))
    pid  = data.get("pair_id", path.stem)
    H, W = data["image"]["height"], data["image"]["width"]
    base = path.parent

    rgb_p = base / f"{pid}_rgb.npy"
    ir_p  = base / f"{pid}_ir.npy"
    if rgb_p.exists() and ir_p.exists():
        rgb = np.load(rgb_p)
        ir  = np.load(ir_p)
    else:
        # fallback: синтетика
        rng = np.random.default_rng(seed)
        rgb = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        ir  = rng.integers(0, 256, (H, W, 1), dtype=np.uint8)

    # Вариант с реальными файлами (только чтение, разрешено):
    # import cv2
    # rgb = cv2.cvtColor(cv2.imread(str(base / f"{pid}_rgb.png")), cv2.COLOR_BGR2RGB)
    # ir  = cv2.imread(str(base / f"{pid}_ir.png"), cv2.IMREAD_GRAYSCALE)[..., None]

    return Pair(pid, rgb, ir, import_flir_json(str(path), pid))