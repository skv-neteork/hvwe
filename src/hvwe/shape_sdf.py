"""shape_sdf — минимальный L3: аналитические SDF-примитивы + CSG, сетка 32^3, локальное окно, нормали, zlib.
Рецепт (JSON-совместимый dict):
  {"prim":"box","center":[0,0,0],"half":[.5,.5,.5]}   sphere(center,r)   cylinder(center,r,h)  (ось Z, h — полувысота)
  capsule(a,b,r)   wedge(center,size=[w,d,h])  (треугольная призма: скат от +x вниз)
  {"op":"union"|"subtract"|"smooth_union","args":[A,B,...],"k":0.1}
Знак: <0 внутри, 0 поверхность, >0 снаружи. wedge — выпуклый (оценка расстояния по плоскостям, не точная в углах)."""
from __future__ import annotations
import struct
import zlib
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

GRID = 32


def _v(x):
    return np.asarray(x, dtype=np.float32)


def sdf_box(p, center, half):
    q = np.abs(p - _v(center)) - _v(half)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def sdf_sphere(p, center, r):
    return np.linalg.norm(p - _v(center), axis=-1) - float(r)


def sdf_cylinder(p, center, r, h):
    d = p - _v(center)
    dx = np.stack([np.hypot(d[..., 0], d[..., 1]) - float(r), np.abs(d[..., 2]) - float(h)], axis=-1)
    return np.minimum(dx.max(axis=-1), 0.0) + np.linalg.norm(np.maximum(dx, 0.0), axis=-1)


def sdf_capsule(p, a, b, r):
    a, b = _v(a), _v(b)
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - float(r)


def sdf_wedge(p, center, size):
    w, d, h = (float(s) / 2.0 for s in size)
    q = p - _v(center)
    planes = [-q[..., 0] - w, q[..., 0] - w, np.abs(q[..., 1]) - d, -q[..., 2] - h, None]
    # скат: плоскость через (+w,-h) и (-w,+h); клин занимает область под ней
    n2 = np.array([h, 0.0, w], dtype=np.float32)
    n2 /= np.linalg.norm(n2)
    pt = np.array([w, 0.0, -h], dtype=np.float32)
    planes[4] = (q - pt) @ n2
    return np.max(np.stack(planes, axis=-1), axis=-1)


_PRIMS = {"box": sdf_box, "sphere": sdf_sphere, "cylinder": sdf_cylinder, "capsule": sdf_capsule, "wedge": sdf_wedge}
_ARGS = {"box": ("center", "half"), "sphere": ("center", "r"), "cylinder": ("center", "r", "h"),
         "capsule": ("a", "b", "r"), "wedge": ("center", "size")}


def smooth_min(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def evaluate(recipe: dict, p: np.ndarray) -> np.ndarray:
    """SDF рецепта в точках p (...,3)."""
    p = np.asarray(p, dtype=np.float32)
    if "prim" in recipe:
        name = recipe["prim"]
        if name not in _PRIMS:
            raise ValueError(f"unknown primitive {name!r}")
        return _PRIMS[name](p, *[recipe[a] for a in _ARGS[name]])
    op, args = recipe.get("op"), recipe.get("args") or []
    if op not in ("union", "subtract", "smooth_union") or len(args) < 2:
        raise ValueError(f"bad op {op!r} / args")
    vals = [evaluate(a, p) for a in args]
    out = vals[0]
    for v in vals[1:]:
        if op == "union":
            out = np.minimum(out, v)
        elif op == "subtract":
            out = np.maximum(out, -v)
        else:
            out = smooth_min(out, v, max(float(recipe.get("k", 0.1)), 1e-6))
    return out


def _grid(lo, hi, n):
    ax = [np.linspace(lo[i], hi[i], n, dtype=np.float32) for i in range(3)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)


@dataclass
class Blueprint:
    lo: Tuple[float, float, float]
    hi: Tuple[float, float, float]
    sdf: np.ndarray  # (n,n,n) float32

    @property
    def step(self):
        return (np.asarray(self.hi) - np.asarray(self.lo)) / (self.sdf.shape[0] - 1)

    def normals(self) -> np.ndarray:
        g = np.gradient(self.sdf, *self.step)
        n = np.stack(g, axis=-1)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def occupancy(self) -> np.ndarray:
        return self.sdf < 0

    def volume(self) -> float:
        return float(self.occupancy().sum() * np.prod(self.step))

    def sample(self, p) -> np.ndarray:
        """Трилинейная интерполяция SDF по сетке (вне сетки — клип к границе)."""
        p = np.asarray(p, dtype=np.float32)
        f = (p - np.asarray(self.lo, dtype=np.float32)) / self.step
        n = self.sdf.shape[0]
        f = np.clip(f, 0, n - 1 - 1e-4)
        i0 = f.astype(int)
        t = f - i0
        out = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1]) * (t[..., 2] if dz else 1 - t[..., 2])
                    out = out + w * self.sdf[i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz]
        return out

    def compress(self) -> bytes:
        head = struct.pack("<6fI", *self.lo, *self.hi, self.sdf.shape[0])
        return zlib.compress(head + self.sdf.astype(np.float16).tobytes(), 6)

    @staticmethod
    def decompress(blob: bytes) -> "Blueprint":
        raw = zlib.decompress(blob)
        v = struct.unpack("<6fI", raw[:28])
        n = v[6]
        sdf = np.frombuffer(raw[28:], dtype=np.float16).astype(np.float32).reshape(n, n, n)
        return Blueprint(tuple(v[:3]), tuple(v[3:6]), sdf)


def compile_recipe(recipe: dict, lo=(-1.0, -1.0, -1.0), hi=(1.0, 1.0, 1.0), n: int = GRID) -> Blueprint:
    """Компиляция рецепта в сетку n^3 (по умолчанию 32^3)."""
    return Blueprint(tuple(map(float, lo)), tuple(map(float, hi)), evaluate(recipe, _grid(lo, hi, n)).astype(np.float32))


def eval_window(recipe: dict, center, size: float, n: int = 32) -> Blueprint:
    """Локальное высокое разрешение: куб со стороной size вокруг center (аналитически, без интерполяции сетки)."""
    c = np.asarray(center, dtype=np.float32)
    h = float(size) / 2.0
    return compile_recipe(recipe, c - h, c + h, n)
