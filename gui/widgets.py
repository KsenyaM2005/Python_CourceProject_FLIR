"""Общие виджеты интерфейса: выбор алгоритмов с параметрами, превью."""
import tkinter as tk
from tkinter import ttk
from typing import Dict, List

import numpy as np
from PIL import Image, ImageTk, ImageDraw


# Настройки полей: для каждого алгоритма — список (имя_в_config, подпись, дефолт, тип)
# Имена должны совпадать с ключами DEFAULT_CONFIG в flir_aug/main.py
ALGO_PARAMS: Dict[int, List[tuple]] = {
    1: [("sigma_rgb", "σ RGB", 10, float), ("sigma_ir_pct", "% ИК", 2.0, float)],
    2: [("scale", "scale", 6.0, float)],
    3: [("scale", "scale", 10.0, float)],
    4: [("k", "k", 3, int)],
    7: [],  # эквализация без параметров
    9: [("dY", "dY", 15.0, float), ("sY", "sY", 1.05, float),
        ("sI", "sI", 1.1, float), ("sQ", "sQ", 0.9, float)],
    10: [],
    11: [],
    12: [("k", "k unsharp", 0.5, float), ("sigma", "σ", 1.2, float)],
    13: [("p1", "патч h", 64, int), ("p2", "патч w", 64, int),
         ("border", "граница", 12, int), ("prob", "вер. B", 0.5, float)],
    14: [("angle", "угол°", 4.0, float), ("scale", "масштаб", 1.03, float),
         ("tx", "tx", 8.0, float), ("ty", "ty", -6.0, float)],
    15: [("gamma", "γ", 1.1, float), ("exposure", "эксп.", 0.95, float)],
    16: [("fog_beta", "β туман", 1.2, float), ("rain_angle", "∠ дождя", 20.0, float),
         ("rain_len", "длина", 20.0, float), ("motion_k", "motion k", 9, int),
         ("defocus_k", "defocus k", 7, int)],
}

ALGO_GROUPS: Dict[int, str] = {
    1:  "1. Шум Гаусса",
    2:  "2. Шум Рэлея (ИК)",
    3:  "3. Экспоненциальный шум (ИК)",
    4:  "4. Усредняющий/медианный фильтр",
    7:  "7. Эквализация гистограмм",
    9:  "9. YIQ-аугментация (RGB)",
    10: "10. RGB→Gray/Binary",
    11: "11. Восстановление цветности",
    12: "12. Собель/Превитт + unsharp",
    13: "13. Смешение патчами α",
    14: "14. Геометрия (7 видов)",
    15: "15. Гамма и экспозиция",
    16: "16. Погодно-оптические искажения",
}


class AlgoSelector(ttk.LabelFrame):
    """Панель с чекбоксами алгоритмов и полями их параметров."""
    def __init__(self, master, title="Алгоритмы и параметры"):
        super().__init__(master, text=title, padding=8)

        self.vars: Dict[int, tk.BooleanVar] = {}
        self.param_vars: Dict[int, Dict[str, tk.Variable]] = {}

        # прокручиваемая область (алгоритмов + параметров много)
        canvas = tk.Canvas(self, height=260, highlightthickness=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)

        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)

        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        row = 0
        for num, text in ALGO_GROUPS.items():
            # чекбокс
            v = tk.BooleanVar(value=True)
            self.vars[num] = v
            cb = ttk.Checkbutton(inner, text=text, variable=v)
            cb.grid(row=row, column=0, columnspan=2, sticky="w",
                    padx=4, pady=(6, 2))
            row += 1

            # параметры (если есть)
            pv: Dict[str, tk.Variable] = {}
            self.param_vars[num] = pv
            params = ALGO_PARAMS.get(num, [])
            if params:
                pf = ttk.Frame(inner)
                pf.grid(row=row, column=0, columnspan=2,
                        sticky="w", padx=(24, 4), pady=(0, 4))
                for i, (name, label, default, typ) in enumerate(params):
                    ttk.Label(pf, text=f"{label}:").grid(
                        row=i // 2, column=(i % 2) * 2,
                        sticky="e", padx=(0, 2), pady=1)
                    if typ is float:
                        var = tk.DoubleVar(value=float(default))
                    elif typ is int:
                        var = tk.IntVar(value=int(default))
                    else:
                        var = tk.StringVar(value=str(default))
                    pv[name] = var
                    e = ttk.Entry(pf, textvariable=var, width=7)
                    e.grid(row=i // 2, column=(i % 2) * 2 + 1,
                           sticky="w", padx=(0, 8), pady=1)
                row += 1

        # кнопки «все/ничего»
        btns = ttk.Frame(self)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="Все", width=8,
                   command=lambda: self._set_all(True)).pack(side="left", padx=2)
        ttk.Button(btns, text="Ничего", width=8,
                   command=lambda: self._set_all(False)).pack(side="left", padx=2)
        ttk.Button(btns, text="Сбросить параметры", width=20,
                   command=self._reset_params).pack(side="right", padx=2)

    def _set_all(self, val: bool):
        for v in self.vars.values():
            v.set(val)

    def _reset_params(self):
        for num, params in ALGO_PARAMS.items():
            pv = self.param_vars.get(num, {})
            for name, label, default, typ in params:
                pv[name].set(default)

    def selected(self) -> List[int]:
        return [n for n, v in self.vars.items() if v.get()]

    def build_config(self, base: dict) -> dict:
        """Возвращает копию base-config, обновлённую значениями из полей."""
        import copy
        cfg = copy.deepcopy(base)
        for num in self.selected():
            section = _config_section(num)
            if section is None:
                continue
            pv = self.param_vars.get(num, {})
            for name, var in pv.items():
                try:
                    cfg[section][name] = var.get()
                except tk.TclError:
                    pass  # невалидное число — оставляем дефолт
        # специальные случаи: geometry.cx/cy подставляются в run_pipeline
        return cfg


def _config_section(num: int):
    """Маппинг номер_алгоритма → ключ в DEFAULT_CONFIG."""
    return {
        1: "gaussian", 2: "rayleigh", 3: "exponential",
        4: "median", 9: "yiq", 12: "unsharp", 13: "patchmix",
        14: "geometry", 15: "gamma_exp", 16: "weather",
    }.get(num)


class ImagePreview(ttk.LabelFrame):
    """Превью изображения с опциональной отрисовкой рамок."""
    def __init__(self, master, title="Превью", size=(360, 270)):
        super().__init__(master, text=title, padding=4)
        self.w, self.h = size
        self.label = ttk.Label(self)
        self.label.pack()
        self._img = None

    def show(self, img: np.ndarray, boxes=None):
        pil = _to_pil(img)
        pil = pil.resize((self.w, self.h), Image.BILINEAR)
        if boxes:
            sx = self.w / img.shape[1]
            sy = self.h / img.shape[0]
            d = ImageDraw.Draw(pil)
            for b in boxes:
                d.rectangle([b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy],
                            outline=(0, 255, 0), width=2)
        self._img = ImageTk.PhotoImage(pil)
        self.label.configure(image=self._img)

    def clear(self):
        self.label.configure(image="")


def _to_pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img.astype(np.uint8)).convert("RGB")
    if img.ndim == 3 and img.shape[-1] == 1:
        return Image.fromarray(img[..., 0].astype(np.uint8)).convert("RGB")
    return Image.fromarray(img.astype(np.uint8))