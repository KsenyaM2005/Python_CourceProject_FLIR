"""Обёртка над run_pipeline для GUI: возвращает и картинки, и JSON-текст."""
from pathlib import Path
from typing import Optional, Dict, Any
import json
import numpy as np

from flir_aug.main import run_pipeline, DEFAULT_CONFIG, CLASSES
from flir_aug.io_utils.loader import load_pair
from flir_aug.io_utils.export import export_flir_json


def run_single(
    json_path: str,
    selected_algos,
    seed: int,
    config: Optional[dict] = None,
    write_disk: bool = False,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        pair = load_pair(json_path, seed=seed)
        cfg = config or DEFAULT_CONFIG
        res = run_pipeline(
            pair, cfg, seed=seed,
            only=selected_algos or None,
            skip=None if selected_algos else list(range(1, 17)),
            out_dir=Path(out_dir) if (write_disk and out_dir) else None,
            dry_run=not write_disk,
        )
        p = res["pair"]
        payload = _payload_from_pair(p)
        return {
            "pair": p,
            "manifest": res["manifest"],
            "annotation_text": json.dumps(payload, indent=2, ensure_ascii=False),
            "error": None,
        }
    except Exception as e:
        return {"pair": None, "manifest": None,
                "annotation_text": "", "error": repr(e)}


def _payload_from_pair(p) -> dict:
    H, W = p.shape
    ann = {"rgb": [], "ir": []}
    for b in p.boxes:
        c = b.clip(W, H)
        ann[b.modality].append({
            "category_id": CLASSES.index(b.cls) + 1,
            "bbox": [float(c.x1), float(c.y1),
                     float(c.x2 - c.x1), float(c.y2 - c.y1)],
            "occluded": int(b.occluded),
            "truncated": int(b.truncated),
        })
    return {
        "pair_id": p.pair_id,
        "image": {"width": W, "height": H},
        "categories": [{"id": i+1, "name": n}
                       for i, n in enumerate(CLASSES)],
        "modalities": {
            "rgb": {"annotations": ann["rgb"]},
            "ir":  {"annotations": ann["ir"]},
        },
    }