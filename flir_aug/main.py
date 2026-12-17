"""
Использование:
    python -m flir_aug.main --input <pair_or_dir> --output <out_dir> \
        --seed 6 [--config configs/weather.json] [--dry-run] \
        [--only 1,4,9,16] [--skip 3,8]

Если --input не передан, запускается синтетическое демо.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

# --- Ядро (данные и манифест) ---
from .core.canonical import Box, Pair
from .core.manifest import Manifest

# --- Экспорт / Импорт ---
from .io_utils.export import export_flir_json, import_flir_json, roundtrip_ok
from .io_utils.loader import load_pair

# --- Алгоритмы аугментации ---
from .augment.noise import GaussianNoise, RayleighNoise, ExponentialNoise
from .augment.denoise import MeanFilter, GaussianFilter, MedianFilter
from .augment.histogram import equalize_rgb_y, equalize_ir
from .augment.yiq import YIQAugment
from .augment.color import rgb2gray, otsu_binary, ColorRestorer
from .augment.gradients import sobel, prewitt, grad_mag, unsharp_mask
from .augment.patchmix import patch_mix_alpha
from .augment.geometry import _affine_matrix, warp_pair
from .augment.gamma_exposure import GammaExposure
from .augment.weather import WeatherOptics

# Список классов фиксируется для экспорта (FLIR ADAS)
CLASSES = ["person", "car", "bicycle"]

# Конфигурация по умолчанию (соответствует параметрам варианта 6)
DEFAULT_CONFIG: Dict[str, Any] = {
    "gaussian": {"sigma_rgb": 10, "sigma_ir_pct": 2.0},
    "rayleigh": {"scale": 6},
    "exponential": {"scale": 10},
    "median": {"k": 3},
    "yiq": {"dY": 15, "sY": 1.05, "sI": 1.1, "sQ": 0.9},
    "unsharp": {"k": 0.5, "sigma": 1.2},
    "patchmix": {"p1": 64, "p2": 64, "border": 12, "chess": False, "prob": 0.5},
    "geometry": {"angle": 4, "scale": 1.03, "tx": 8, "ty": -6, "flip_h": False},
    "gamma_exp": {"gamma": 1.1, "exposure": 0.95},
    "weather": {"fog_beta": 1.2, "rain_angle": 20, "rain_len": 20,
                "motion_k": 9, "defocus_k": 7},
}


def _deep_merge(a: dict, b: dict) -> dict:
    """Рекурсивное слияние словарей конфигурации."""
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def run_pipeline(
        pair: Pair,
        config: dict,
        seed: int,
        only: Optional[List[int]] = None,
        skip: Optional[List[int]] = None,
        out_dir: Optional[Path] = None,
        dry_run: bool = False,
) -> dict:
    """
    Главный пайплайн аугментации.
    Применяет алгоритмы из ядра (и расширения) к паре RGB+IR.
    """
    rng = np.random.default_rng(seed)
    manifest = Manifest(seed=seed, variant="6")

    only_set = set(only or [])
    skip_set = set(skip or [])

    def active(n: int) -> bool:
        """Проверка, нужно ли выполнять шаг n."""
        return (not only_set or n in only_set) and (n not in skip_set)

    # Размеры исходного кадра (до геометрии)
    H, W = pair.shape

    # 1. Шум Гаусса
    if active(1):
        g = GaussianNoise(**config["gaussian"])
        pair.rgb = g(pair.rgb, rng, ir=False)
        pair.ir = g(pair.ir, rng, ir=True)
        manifest.add("rgb", g.describe())
        manifest.add("ir", g.describe())

    # 2. Шум Рэлея (только ИК)
    if active(2):
        r = RayleighNoise(**config["rayleigh"])
        pair.ir = r(pair.ir, rng, ir=True)
        manifest.add("ir", r.describe())

    # 3. Экспоненциальный шум (только ИК)
    if active(3):
        e = ExponentialNoise(**config["exponential"])
        pair.ir = e(pair.ir, rng, ir=True)
        manifest.add("ir", e.describe())

    # 4. Усредняющий / медианный фильтр (п.4-6)
    if active(4):
        mf = MedianFilter(**config["median"])
        pair.rgb = mf(pair.rgb)
        pair.ir = mf(pair.ir)
        manifest.add("both", mf.describe())

    # 7. Эквализация гистограмм (Y для RGB, интенсивность для ИК)
    if active(7):
        pair.rgb = equalize_rgb_y(pair.rgb)
        pair.ir = equalize_ir(pair.ir)
        manifest.add("rgb", {"name": "EqualizeY"})
        manifest.add("ir", {"name": "EqualizeIR"})

    # 9. YIQ аугментация (на RGB)
    if active(9):
        y = YIQAugment(**config["yiq"])
        pair.rgb = y(pair.rgb)
        manifest.add("rgb", y.describe())

    # 10. RGB -> Gray / Binary
    if active(10):
        gray = rgb2gray(pair.rgb)
        _ = otsu_binary(gray)  # результат в пайплайн не идёт, только проверка
        manifest.add("rgb", {"name": "OtsuBinary"})

    # 11. Восстановление цветности
    if active(11):
        # Для демонстрации берём статистику текущего кадра как эталонную
        ref_mean = pair.rgb.reshape(-1, 3).mean(0)
        ref_std = pair.rgb.reshape(-1, 3).std(0) + 1.0
        cr = ColorRestorer(ref_mean * 0.9, ref_std * 0.9)
        pair.rgb = cr(pair.rgb)
        manifest.add("rgb", cr.describe())

    # 12. Градиенты + нерезкое маскирование (на ИК)
    if active(12):
        g_ir = pair.ir[..., 0] if pair.ir.ndim == 3 else pair.ir
        gx, gy = sobel(g_ir.astype(np.float32))
        _ = grad_mag(gx, gy)  # вычисляем, но в пайплайн не пишем
        # Применяем unsharp к исходному ИК
        pair.ir = unsharp_mask(g_ir, **config["unsharp"])[..., None]
        manifest.add("ir", {"name": "SobelUnsharp", **config["unsharp"]})

    # 13. Смешение патчами с α-переходом (на RGB)
    if active(13):
        imgB = np.roll(pair.rgb, 40, axis=1)
        pm = config["patchmix"]
        # поддержка и старого ключа "patch", и нового "p1"/"p2"
        if "p1" in pm:
            p1, p2 = pm["p1"], pm.get("p2", pm["p1"])
        else:
            p1 = p2 = pm.get("patch", 64)
        mixed = patch_mix_alpha(
            pair.rgb, imgB,
            p1=p1, p2=p2,
            border=pm["border"],
            rng=rng,
            chess=pm.get("chess", False),
            prob=pm.get("prob", 0.5),
        )
        pair.rgb = mixed
        manifest.add("rgb", {
            "name": "PatchMixAlpha",
            "p1": p1, "p2": p2, "border": pm["border"],
            "chess": pm.get("chess", False), "prob": pm.get("prob", 0.5),
        })

    # 14. Геометрические преобразования (согласованно для пары)
    if active(14):
        M = _affine_matrix(cx=W / 2, cy=H / 2, **config["geometry"])
        pair = warp_pair(pair, M, forbid_reflection_classes=("car",))
        manifest.add("pair", {"name": "Affine", "matrix": M.tolist()})

    # 15. Расширение: гамма и экспозиция
    if active(15):
        ge = GammaExposure(**config["gamma_exp"])
        pair.rgb = ge(pair.rgb)
        pair.ir = ge(pair.ir)
        manifest.add("both", ge.describe())

    # 16. Уникальный: погодно-оптические искажения
    if active(16):
        wo = WeatherOptics(**config["weather"])
        pair.rgb = wo(pair.rgb, rng)
        manifest.add("rgb", wo.describe())

    result = {"pair": pair, "manifest": manifest}

    # Сохранение результатов (если не dry-run)
    # Сохранение результатов (если не dry-run)
    if out_dir is not None and not dry_run:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Разметка FLIR thermal JSON + roundtrip
        ann_path = out_dir / "annotations" / f"{pair.pair_id}.json"
        export_flir_json(pair, str(ann_path), CLASSES)
        boxes_back = import_flir_json(str(ann_path), pair.pair_id)
        if not roundtrip_ok(pair.boxes, boxes_back, tol=1e-2):
            raise RuntimeError(
                f"Roundtrip FLIR JSON FAILED for pair {pair.pair_id}: "
                "сохранённые и прочитанные рамки не совпадают."
            )

        # Результирующие изображения
        img_dir = out_dir / "images"
        img_dir.mkdir(exist_ok=True)
        _save_images(pair, img_dir)

        # Манифест
        manifest.save(str(out_dir / "manifest.json"))

        result["files"] = [
            str(ann_path),
            str(img_dir / f"{pair.pair_id}_rgb.png"),
            str(img_dir / f"{pair.pair_id}_ir.png"),
        ]
        result["manifest_path"] = str(out_dir / "manifest.json")

    return result


def _save_images(pair: Pair, img_dir: Path) -> None:
    """Сохраняет RGB и ИК-кадры (PNG) в img_dir."""
    from PIL import Image

    rgb = pair.rgb
    ir = pair.ir
    if ir.ndim == 3 and ir.shape[-1] == 1:
        ir = ir[..., 0]
    elif ir.ndim == 3 and ir.shape[-1] == 3:
        ir = ir[..., 0]

    Image.fromarray(rgb.astype(np.uint8)).save(
        img_dir / f"{pair.pair_id}_rgb.png")
    Image.fromarray(ir.astype(np.uint8)).save(
        img_dir / f"{pair.pair_id}_ir.png")

def _demo_pair(seed: int = 6) -> Pair:
    """Генерация синтетической пары для демо, если нет --input."""
    rng = np.random.default_rng(seed)
    H, W = 480, 640
    rgb = rng.integers(30, 220, (H, W, 3), dtype=np.uint8)
    ir = rng.integers(20, 200, (H, W, 1), dtype=np.uint8)
    boxes = [
        Box("flir_00001", "rgb", 100, 120, 180, 300, "person"),
        Box("flir_00001", "ir", 102, 121, 181, 301, "person"),
        Box("flir_00001", "rgb", 400, 200, 560, 300, "car"),
        Box("flir_00001", "ir", 401, 201, 561, 301, "car"),
        Box("flir_00001", "rgb", 250, 350, 300, 420, "bicycle"),
        Box("flir_00001", "ir", 251, 351, 301, 421, "bicycle"),
    ]
    return Pair("flir_00001", rgb, ir, boxes)


def _parse_ids(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flir_aug",
        description="Аугментация RGB+IR пар для детекции (Вариант 6: FLIR ADAS)"
    )
    p.add_argument("--input", type=str, default=None,
                   help="Файл FLIR JSON или папка (пусто = синтетическое демо)")
    p.add_argument("--output", type=str, default="out/out_batch/",
                   help="Каталог для сохранения (по умолчанию out/out_batch/)")
    p.add_argument("--seed", type=int, default=6,
                   help="Фиксированный seed для воспроизводимости")
    p.add_argument("--config", type=str, default=None,
                   help="JSON-файл с переопределением параметров аугментации")
    p.add_argument("--only", type=str, default=None,
                   help="Список активных номеров, напр. 1,4,9,16")
    p.add_argument("--skip", type=str, default=None,
                   help="Список пропускаемых номеров, напр. 3,8")
    p.add_argument("--dry-run", action="store_true",
                   help="Выполнить без сохранения файлов на диск")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    # Слияние конфигурации
    cfg = DEFAULT_CONFIG
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[ERR] Конфиг не найден: {config_path}", file=sys.stderr)
            return 2
        try:
            user_cfg = json.loads(config_path.read_text("utf-8"))
            cfg = _deep_merge(cfg, user_cfg)
        except Exception as e:
            print(f"[ERR] Ошибка чтения конфига: {e}", file=sys.stderr)
            return 2

    # Загрузка данных
    if args.input is None:
        pair = _demo_pair(args.seed)
        src_note = "synthetic_demo"
    else:
        path = Path(args.input)
        if not path.exists():
            print(f"[ERR] Путь не существует: {path}", file=sys.stderr)
            return 2

        # Если папка — ищем первый JSON внутри
        if path.is_dir():
            cands = sorted(path.glob("*.json"))
            if not cands:
                print(f"[ERR] В папке {path} нет *.json", file=sys.stderr)
                return 2
            path = cands[0]

        try:
            pair = load_pair(str(path), seed=args.seed)
            src_note = str(path)
        except Exception as e:
            print(f"[ERR] Не удалось загрузить пару: {e}", file=sys.stderr)
            return 2

    # Запуск пайплайна
    try:
        only_ids = _parse_ids(args.only) if args.only else None
        skip_ids = _parse_ids(args.skip) if args.skip else None

        result = run_pipeline(
            pair, cfg,
            seed=args.seed,
            only=only_ids,
            skip=skip_ids,
            out_dir=Path(args.output),
            dry_run=args.dry_run,
        )
    except Exception as e:
        print(f"[FAIL] Ошибка пайплайна: {e}", file=sys.stderr)
        return 1

    # Отчёт
    print(f"[OK] Вариант: 6 (FLIR ADAS)")
    print(f"     Источник: {src_note}")
    print(f"     Seed: {args.seed}")
    print(f"     Операций в манифесте: {len(result['manifest'].ops)}")
    print(f"     Рамок после аугментации: {len(result['pair'].boxes)}")
    if not args.dry_run:
        print(f"     Результаты: {Path(args.output).resolve()}")
    else:
        print(f"     (dry-run, файлы не сохранены)")

    return 0


if __name__ == "__main__":
    sys.exit(main())