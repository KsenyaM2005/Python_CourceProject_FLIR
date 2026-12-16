"""
Собирает data/flir_******.json из flir_align/coco_annotations/test.json
для уже сконвертированной пары flir_******_rgb.npy / flir_******_ir.npy
"""
import json
from pathlib import Path

ROOT      = Path("flir_align")


CLASSES = ["person", "car", "bicycle"]
COCO_CAT_MAP = {1: "person", 2: "bicycle", 3: "car"}


def main():

    r1 = list(range(8864, 8884+1))
    l2 = [2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 16, 16, 18, 19, 21, 22, 24, 25, 26, 30]

    for idx in r1:
        COCO_PATH = ROOT / "coco_annotations" / "test.json"
        coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))

        length = 5
        number = f"{idx:0{length}d}"

        PAIR_ID = "flir_" + number
        STEM = "FLIR_" + number

        # 1. Находим image_id для нашей пары
        img_rec = next((i for i in coco["images"]
                        if Path(i["file_name"]).stem == STEM), None)
        if img_rec is None:
            raise SystemExit(f"{STEM} не найден в {COCO_PATH}")

        W, H = img_rec["width"], img_rec["height"]

        # 2. Собираем аннотации
        anns = [a for a in coco["annotations"] if a["image_id"] == img_rec["id"]]
        print(f"Найдено аннотаций в COCO: {len(anns)}")

        rgb_anns, ir_anns = [], []
        for a in anns:
            cat_name = COCO_CAT_MAP.get(a["category_id"])
            if cat_name not in CLASSES:
                continue
            # COCO bbox = [x, y, w, h] -> уже то, что нужно
            bbox = [float(v) for v in a["bbox"]]
            entry = {
                "category_id": CLASSES.index(cat_name) + 1,
                "bbox": bbox,
                "occluded": int(a.get("iscrowd", 0)),
                "truncated": 0,
            }
            rgb_anns.append(entry)
            ir_anns.append(entry)

        payload = {
            "pair_id": PAIR_ID,
            "image": {"width": W, "height": H},
            "categories": [{"id": i + 1, "name": n}
                           for i, n in enumerate(CLASSES)],
            "modalities": {
                "rgb": {"annotations": rgb_anns},
                "ir":  {"annotations": ir_anns},
            },
        }
        Path("data").mkdir(exist_ok=True)
        (Path("data") / f"{PAIR_ID}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"[OK] data/{PAIR_ID}.json создан, рамок: {len(rgb_anns)}")



    for idx in l2:
        COCO_PATH = ROOT / "coco_annotations" / "train.json"
        coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))

        length = 5
        number = f"{idx:0{length}d}"

        PAIR_ID = "flir_" + number
        STEM = "FLIR_" + number

        # 1. Находим image_id для нашей пары
        img_rec = next((i for i in coco["images"]
                        if Path(i["file_name"]).stem == STEM), None)
        if img_rec is None:
            raise SystemExit(f"{STEM} не найден в {COCO_PATH}")

        W, H = img_rec["width"], img_rec["height"]

        # 2. Собираем аннотации
        anns = [a for a in coco["annotations"] if a["image_id"] == img_rec["id"]]
        print(f"Найдено аннотаций в COCO: {len(anns)}")

        rgb_anns, ir_anns = [], []
        for a in anns:
            cat_name = COCO_CAT_MAP.get(a["category_id"])
            if cat_name not in CLASSES:
                continue
            # COCO bbox = [x, y, w, h] -> уже то, что нужно
            bbox = [float(v) for v in a["bbox"]]
            entry = {
                "category_id": CLASSES.index(cat_name) + 1,
                "bbox": bbox,
                "occluded": int(a.get("iscrowd", 0)),
                "truncated": 0,
            }
            rgb_anns.append(entry)
            ir_anns.append(entry)

        payload = {
            "pair_id": PAIR_ID,
            "image": {"width": W, "height": H},
            "categories": [{"id": i + 1, "name": n}
                           for i, n in enumerate(CLASSES)],
            "modalities": {
                "rgb": {"annotations": rgb_anns},
                "ir":  {"annotations": ir_anns},
            },
        }
        Path("data").mkdir(exist_ok=True)
        (Path("data") / f"{PAIR_ID}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"[OK] data/{PAIR_ID}.json создан, рамок: {len(rgb_anns)}")


if __name__ == "__main__":
    main()