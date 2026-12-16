"""Главное окно приложения: две вкладки."""
import tkinter as tk
from tkinter import ttk

from .single_tab import SingleTab
from .batch_tab import BatchTab


class FlirAugApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FLIR ADAS — Аугментация RGB+IR (вариант 6)")
        self.geometry("1200x820")
        self.minsize(1000, 700)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)

        nb.add(SingleTab(nb), text="Одна пара")
        nb.add(BatchTab(nb),  text="Датасет (массово)")

        # Строка состояния
        self.status = tk.StringVar(value="Готово")
        ttk.Label(self, textvariable=self.status, relief="sunken",
                  anchor="w", padding=4).pack(fill="x", side="bottom")