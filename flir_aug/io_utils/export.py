import json
from pathlib import Path
from typing import List
from ..core.canonical import Box, Pair

def export_flir_json(pair: Pair, path: str, classes: List[str]) -> dict:
    H, W = pair.shape
    ann = {"rgb": [], "ir": []}
    for b in pair.boxes:
        c = b.clip(W, H)
        ann[b.modality].append({
            "category_id": classes.index(b.cls) + 1,
            "bbox": [float(c.x1), float(c.y1),
                     float(c.x2 - c.x1), float(c.y2 - c.y1)],
            "occluded": int(b.occluded),
            "truncated": int(b.truncated),
        })
    payload = {
        "pair_id": pair.pair_id,
        "image": {"width": W, "height": H},
        "categories": [{"id": i+1, "name": n} for i, n in enumerate(classes)],
        "modalities": {
            "rgb": {"annotations": ann["rgb"]},
            "ir":  {"annotations": ann["ir"]},
        },
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

def import_flir_json(path: str, pair_id: str) -> List[Box]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    id2name = {c["id"]: c["name"] for c in data["categories"]}
    out = []
    for mod in ("rgb", "ir"):
        for a in data["modalities"][mod]["annotations"]:
            x, y, w, h = a["bbox"]
            out.append(Box(pair_id, mod, x, y, x + w, y + h,
                           id2name[a["category_id"]],
                           a.get("occluded", 0), a.get("truncated", 0)))
    return out

def roundtrip_ok(a: List[Box], b: List[Box], tol: float = 1e-3) -> bool:
    if len(a) != len(b): return False
    for x, y in zip(a, b):
        for f in ("x1", "y1", "x2", "y2"):
            if abs(getattr(x, f) - getattr(y, f)) > tol:
                return False
    return True