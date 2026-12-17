"""Вкладка «Одна пара»: выбор папки + pair_id, параметры, превью, JSON."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import numpy as np

from .widgets import AlgoSelector, ImagePreview
from .runner import run_single


class SingleTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=10)
        self._pairs_cache = []
        self._last_orig_rgb = None    # исходный RGB
        self._last_orig_ir  = None    # исходный IR
        self._last_aug_pair = None    # результат аугментации
        self._show_original = False   # текущий режим превью
        self._build()

        self.folder_var.set(str(Path("data").resolve()))
        self._refresh_pairs()

    # UI
    def _build(self):
        # Верх: выбор папки и индекса
        top = ttk.LabelFrame(self, text="Выбор пары", padding=8)
        top.pack(fill="x")

        self.folder_var = tk.StringVar()
        self.pair_var   = tk.StringVar()

        ttk.Label(top, text="Папка с файлами:", width=18, anchor="w")\
            .grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(top, textvariable=self.folder_var, width=55)\
            .grid(row=0, column=1, padx=4, sticky="ew")
        ttk.Button(top, text="…", width=3, command=self._pick_folder)\
            .grid(row=0, column=2)
        ttk.Button(top, text="Обновить", width=10, command=self._refresh_pairs)\
            .grid(row=0, column=3, padx=(4, 0))

        ttk.Label(top, text="Индекс (pair_id):", width=18, anchor="w")\
            .grid(row=1, column=0, sticky="w", pady=2)
        self.pair_combo = ttk.Combobox(top, textvariable=self.pair_var,
                                       width=52, state="normal")
        self.pair_combo.grid(row=1, column=1, padx=4, sticky="ew")
        self.pair_combo.bind("<<ComboboxSelected>>", self._on_pair_selected)
        ttk.Label(top, text="напр. flir_00002", foreground="#777")\
            .grid(row=1, column=2, columnspan=2, sticky="w", padx=(4, 0))

        self.status_lbl = ttk.Label(top, text="", foreground="#555")
        self.status_lbl.grid(row=2, column=0, columnspan=4,
                             sticky="w", pady=(4, 0))
        top.columnconfigure(1, weight=1)

        # Середина: алгоритмы + параметры
        mid = ttk.Frame(self)
        mid.pack(fill="x", pady=(8, 4))

        self.algo = AlgoSelector(mid, title="Алгоритмы и параметры")
        self.algo.pack(side="left", fill="both", expand=True)

        right = ttk.LabelFrame(mid, text="Параметры", padding=8)
        right.pack(side="left", fill="y", padx=(8, 0))

        ttk.Label(right, text="Seed:").grid(row=0, column=0, sticky="w")
        self.seed_var = tk.IntVar(value=6)
        ttk.Entry(right, textvariable=self.seed_var, width=8)\
            .grid(row=0, column=1)

        self.save_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="Сохранить на диск",
                        variable=self.save_var)\
            .grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Label(right, text="Папка вывода:")\
            .grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.out_var = tk.StringVar(value="out/out_single")
        ttk.Entry(right, textvariable=self.out_var, width=18)\
            .grid(row=2, column=1, pady=(4, 0))

        ttk.Button(right, text="Применить",
                   command=self._run)\
            .grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        # Низ: превью + JSON
        bottom = ttk.Frame(self)
        bottom.pack(fill="both", expand=True, pady=(8, 0))

        # Левая колонка: кнопка + прокручиваемая область с превью
        left = ttk.Frame(bottom)
        left.pack(side="left", fill="y")

        # Кнопка переключения закреплена сверху
        self.toggle_btn = ttk.Button(
            left, text="Показать исходные",
            command=self._toggle_view, state="disabled")
        self.toggle_btn.pack(side="top", pady=(0, 4), fill="x")

        # Прокручиваемая область для двух превью
        canvas = tk.Canvas(left, width=340, height=540,
                           highlightthickness=0)
        vsb = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
        prev = ttk.Frame(canvas)

        canvas.create_window((0, 0), window=prev, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)
        prev.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )

        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # Превью
        self.prev_rgb = ImagePreview(prev, "RGB", size=(320, 240))
        self.prev_rgb.pack(pady=2)
        self.prev_ir = ImagePreview(prev, "ИК", size=(320, 240))
        self.prev_ir.pack(pady=2)

        # колесо мыши для прокрутки (Windows)
        def _on_wheel(event):
            canvas.yview_scroll(int(-event.delta / 120), "units")

        canvas.bind("<Enter>", lambda e: canvas.bind_all(
            "<MouseWheel>", _on_wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        # Правая часть: JSON
        json_frame = ttk.LabelFrame(bottom,
                                    text="Результирующая разметка (FLIR JSON)")
        json_frame.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.json_text = tk.Text(json_frame, wrap="none",
                                 font=("Consolas", 9))
        self.json_text.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(json_frame, command=self.json_text.yview)
        sb.pack(side="right", fill="y")
        self.json_text.configure(yscrollcommand=sb.set)

    # Обработчики
    def _pick_folder(self):
        p = filedialog.askdirectory()
        if p:
            self.folder_var.set(p)
            self._refresh_pairs()

    def _refresh_pairs(self):
        folder = Path(self.folder_var.get())
        if not folder.exists():
            self._pairs_cache = []
            self.pair_combo["values"] = []
            self.status_lbl.configure(text="Папка не существует",
                                      foreground="red")
            return

        pairs = []
        for js in sorted(folder.glob("*.json")):
            pid = js.stem
            if (folder / f"{pid}_rgb.npy").exists() and \
               (folder / f"{pid}_ir.npy").exists():
                pairs.append(pid)

        self._pairs_cache = pairs
        self.pair_combo["values"] = pairs

        if pairs:
            if self.pair_var.get() not in pairs:
                self.pair_var.set(pairs[0])
            self._on_pair_selected()
        else:
            self.status_lbl.configure(
                text="Нет полных троек <pair_id>.json + _rgb.npy + _ir.npy",
                foreground="red")

    def _on_pair_selected(self, event=None):
        folder = Path(self.folder_var.get())
        pid = self.pair_var.get().strip()
        if not pid:
            return
        rgb_p = folder / f"{pid}_rgb.npy"
        ir_p  = folder / f"{pid}_ir.npy"
        js_p  = folder / f"{pid}.json"

        missing = [p.name for p in (rgb_p, ir_p, js_p) if not p.exists()]
        if missing:
            self.status_lbl.configure(
                text=f"Нет файлов: {', '.join(missing)}",
                foreground="red")
            self.prev_rgb.clear(); self.prev_ir.clear()
            return

        try:
            rgb = np.load(rgb_p)
            ir  = np.load(ir_p)
        except Exception as e:
            self.status_lbl.configure(text=f"Ошибка загрузки: {e}",
                                      foreground="red")
            return

        problems = []
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            problems.append(f"RGB должен быть (H,W,3), получил {rgb.shape}")
        if ir.ndim not in (2, 3) or (ir.ndim == 3 and ir.shape[-1] != 1):
            problems.append(f"IR должен быть (H,W) или (H,W,1), получил {ir.shape}")
        if rgb.shape[:2] != ir.shape[:2]:
            problems.append(
                f"Размеры RGB {rgb.shape[:2]} и IR {ir.shape[:2]} не совпадают")

        if problems:
            self.status_lbl.configure(text=" | ".join(problems),
                                      foreground="red")
            self.prev_rgb.clear(); self.prev_ir.clear()
            return

        self.status_lbl.configure(
            text=f"OK: {pid} | RGB {rgb.shape}, IR {ir.shape}",
            foreground="green")

        # сохраняем исходные для переключателя
        self._last_orig_rgb = rgb
        self._last_orig_ir  = ir
        self._last_aug_pair = None
        self._show_original = True
        self.toggle_btn.configure(state="disabled",
                                  text="Показать исходные")

        self.prev_rgb.show(rgb)
        self.prev_ir.show(ir)
        self.json_text.delete("1.0", "end")

    def _run(self):
        folder = Path(self.folder_var.get())
        pid = self.pair_var.get().strip()
        if not folder.exists() or not pid:
            messagebox.showwarning("Нет данных",
                                   "Выберите папку и индекс (pair_id)")
            return

        rgb_p = folder / f"{pid}_rgb.npy"
        ir_p  = folder / f"{pid}_ir.npy"
        js_p  = folder / f"{pid}.json"
        missing = [p.name for p in (rgb_p, ir_p, js_p) if not p.exists()]
        if missing:
            messagebox.showerror("Нет файлов", f"Не найдены: {', '.join(missing)}")
            return

        selected = self.algo.selected()
        if not selected:
            messagebox.showinfo("Алгоритмы",
                                "Выберите хотя бы один алгоритм")
            return

        # собираем config из полей параметров
        from flir_aug.main import DEFAULT_CONFIG
        cfg = self.algo.build_config(DEFAULT_CONFIG)

        res = run_single(
            str(js_p),
            selected_algos=selected,
            seed=int(self.seed_var.get()),
            config=cfg,
            write_disk=self.save_var.get(),
            out_dir=self.out_var.get() if self.save_var.get() else None,
        )

        self.json_text.delete("1.0", "end")
        if res["error"]:
            self.json_text.insert("end", f"ОШИБКА:\n{res['error']}")
            messagebox.showerror("Ошибка", res["error"])
            return

        self.json_text.insert("end", res["annotation_text"])

        p = res["pair"]
        self._last_aug_pair = p
        self._show_original = False
        self.toggle_btn.configure(state="normal",
                                  text="Показать исходные")

        self.prev_rgb.show(p.rgb,
                           [b for b in p.boxes if b.modality == "rgb"])
        self.prev_ir.show(p.ir,
                          [b for b in p.boxes if b.modality == "ir"])

        if self.save_var.get():
            messagebox.showinfo(
                "Сохранено",
                f"Файлы сохранены в:\n{Path(self.out_var.get()).resolve()}")

    # Переключатель «исходные/аугментированные»
    def _toggle_view(self):
        """Переключает превью между исходными и аугментированными."""
        if self._last_orig_rgb is None or self._last_orig_ir is None:
            return

        if self._last_aug_pair is None:
            self._show_original = True
            self.toggle_btn.configure(text="Показать аугментированные")
            return

        if self._show_original:
            # сейчас исходные → показываем аугментированные
            p = self._last_aug_pair
            self.prev_rgb.show(p.rgb,
                               [b for b in p.boxes if b.modality == "rgb"])
            self.prev_ir.show(p.ir,
                              [b for b in p.boxes if b.modality == "ir"])
            self._show_original = False
            self.toggle_btn.configure(text="Показать исходные")
        else:
            # сейчас аугментированные → показываем исходные
            self.prev_rgb.show(self._last_orig_rgb)
            self.prev_ir.show(self._last_orig_ir)
            self._show_original = True
            self.toggle_btn.configure(text="Показать аугментированные")