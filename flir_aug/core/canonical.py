from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import numpy as np

@dataclass
class Box:
    pair_id: str
    modality: str          # "rgb" | "ir"
    x1: float; y1: float; x2: float; y2: float   # [x1,x2) x [y1,y2), px
    cls: str
    occluded: int = 0
    truncated: int = 0

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def clip(self, W: int, H: int) -> "Box":
        return Box(self.pair_id, self.modality,
                   max(0.0, min(self.x1, W)), max(0.0, min(self.y1, H)),
                   max(0.0, min(self.x2, W)), max(0.0, min(self.y2, H)),
                   self.cls, self.occluded, self.truncated)

    def is_degenerate(self, W: int, H: int, min_vis: float = 0.3) -> bool:
        a0 = self.area()
        if a0 <= 0:
            return True
        c = self.clip(W, H)
        return (c.area() / a0 < min_vis) or (c.area() < 1.0)


@dataclass
class Pair:
    pair_id: str
    rgb: np.ndarray
    ir:  np.ndarray
    boxes: List[Box] = field(default_factory=list)

    @property
    def shape(self):
        return self.rgb.shape[:2]