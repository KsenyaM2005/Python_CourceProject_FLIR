import json
from pathlib import Path

class Manifest:
    def __init__(self, seed: int, variant: str = "6"):
        self.seed, self.variant, self.ops = seed, variant, []
    def add(self, modality: str, desc: dict):
        self.ops.append({"modality": modality, **desc})
    def save(self, path: str):
        Path(path).write_text(json.dumps(
            {"variant": self.variant, "seed": self.seed,
             "operations": self.ops}, indent=2), encoding="utf-8")