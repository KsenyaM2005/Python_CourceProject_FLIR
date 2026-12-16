"""Вкладка «Датасет»: массовая аугментация папки с фиксированной структурой."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import json, threading, time

from .widgets import AlgoSelector
from .runner import run_single


class BatchTab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=10)
        self._build()
        self._stop = False

    def _build(self):
        top = ttk.LabelFrame(self, text="Папка датасета", padding=8)
        top.pack(fill="x")

        self.in_var = tk.StringVar()
        self.out_var = tk.StringVar(value="out/out_batch")
        self.seed_var = tk.IntVar(value=6)

        ttk.Label(top, text="Входная папка:").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.in_var, width=60)\
            .grid(row=0, column=1, padx=4)
        ttk.Button(top, text="…", width=3,
                   command=self._pick_in).grid(row=0, column=2)

        ttk.Label(top, text="Выходная папка:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(top, textvariable=self.out_var, width=60)\
            .grid(row=1, column=1, padx=4)
        ttk.Button(top, text="…", width=3,
                   command=self._pick_out).grid(row=1, column=2)

        ttk.Label(top, text="Seed:").grid(row=2, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.seed_var, width=8)\
            .grid(row=2, column=1, sticky="w", padx=4)

        ttk.Label(top,
                  text="Структура папки: <pair_id>.json + <pair_id>_rgb.npy + <pair_id>_ir.npy",
                  foreground="#555").grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

        mid = ttk.Frame(self)
        mid.pack(fill="x", pady=(8, 4))
        self.algo = AlgoSelector(mid)
        self.algo.pack(side="left", fill="both", expand=True)

        btns = ttk.Frame(mid)
        btns.pack(side="left", fill="y", padx=(8, 0))
        self.start_btn = ttk.Button(btns, text="Запустить", command=self._start)
        self.start_btn.pack(fill="x")
        self.stop_btn = ttk.Button(btns, text="Стоп", command=self._stop_click,
                                   state="disabled")
        self.stop_btn.pack(fill="x", pady=(4, 0))

        self.progress = ttk.Progressbar(self, mode="determinate")
        self.progress.pack(fill="x", pady=(4, 0))

        log_frame = ttk.LabelFrame(self, text="Лог")
        log_frame.pack(fill="both", expand=True, pady=(4, 0))
        self.log = tk.Text(log_frame, height=12, font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)

    def _pick_in(self):
        p = filedialog.askdirectory()
        if p: self.in_var.set(p)

    def _pick_out(self):
        p = filedialog.askdirectory()
        if p: self.out_var.set(p)

    def _log(self, msg: str):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    def _stop_click(self):
        self._stop = True

    def _start(self):
        in_dir = Path(self.in_var.get())
        if not in_dir.exists():
            messagebox.showwarning("Ошибка", "Входная папка не существует")
            return
        algos = self.algo.selected()
        if not algos:
            messagebox.showinfo("Алгоритмы", "Выберите хотя бы один алгоритм")
            return

        jsons = sorted(in_dir.glob("*.json"))
        if not jsons:
            messagebox.showwarning("Нет данных", "В папке нет *.json")
            return

        self._stop = False
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress.configure(maximum=len(jsons), value=0)
        self.log.delete("1.0", "end")

        from flir_aug.main import DEFAULT_CONFIG
        cfg = self.algo.build_config(DEFAULT_CONFIG)

        threading.Thread(
            target=self._worker,
            args=(jsons, algos, int(self.seed_var.get()),
                  Path(self.out_var.get()), cfg),
            daemon=True,
        ).start()

    def _worker(self, jsons, algos, seed, out_dir, cfg):
        ok = fail = 0
        for i, js in enumerate(jsons, 1):
            if self._stop:
                self._log(f"[STOP] прервано на {js.name}")
                break
            try:
                res = run_single(
                    str(js), selected_algos=algos, seed=seed,
                    config=cfg,
                    write_disk=True,
                    out_dir=str(out_dir / js.stem),
                )
                if res["error"]:
                    fail += 1
                    self._log(f"[FAIL] {js.name}: {res['error']}")
                else:
                    ok += 1
                    n_boxes = len(res["pair"].boxes)
                    self._log(f"[OK] {js.name}: рамок={n_boxes}")
            except Exception as e:
                fail += 1
                self._log(f"[FAIL] {js.name}: {e!r}")
            self.progress.configure(value=i)
        self._log(f"Готово. Успешно: {ok}, ошибок: {fail}")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")