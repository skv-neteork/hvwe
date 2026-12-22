"""
mental_workspace.py — Универсальное 3D-воображение Правого полушария («прикинуть в голове»).
Источники геометрии мира (откуда берётся карта):
  1) Реальная память робота: живые объекты сцены (core.instances), реальный 3D scene_graph.json
     + свойства объектов из PropertyMemory (solid/passable/movable/supportive)
     + локальные отклонения физики из PlacePhysics (physics_map).
  2) Мысленный чертёж от LLM / человека (когда робот там ещё не был, но получил описание коридора, лестницы или багажника).
Движок движения:
  - Чистый numpy (без обязательной зависимости от PyTorch; опциональный CUDA-путь используется только если torch доступен).
  - Грубая 3D-вокселизация «на глаз» (шаг ~12-16 см) + родной 6-DOF планировщик VoxelAssemblySolver (24 ориентации SO(3) + дуга swept_mask),
    с честной фиксацией входной и выходной позы (никакой телепортации сквозь стены на старте!).
  - Реальная 3D-навигация и 3D-пронос (imagine_route_walk / imagine_carry_3d) по AABB-препятствиям из scene_graph.json
    с детерминированным A* на XZ-сетке, проверкой прямого и повёрнутых (90°/наклон) вариантов и учётом PropertyMemory + physics_map.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .canonical_priors import infer_movable_prior, raw_objects_from_scene, resolve_scene_scale
from .spatial_fit import check_aperture_passage, pack_objects_in_container
from .voxel_assembly import VoxelAssemblySolver, _build_strict_so3_graph, _compute_free_map

try:
    import torch as _torch
    _HAS_TORCH = True
except ImportError:
    _torch = None
    _HAS_TORCH = False


def _as_np(x: Any, dtype: Any = np.float32) -> np.ndarray:
    """Мягкое приведение list/tuple/ndarray/torch.Tensor к numpy.ndarray без обязательного import torch."""
    if isinstance(x, np.ndarray):
        return x.astype(dtype, copy=False) if dtype is not None else x
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        arr = x.detach().cpu().numpy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(x, dtype=dtype)


def voxelize_object_coarse(
    size_xyz: Tuple[float, float, float],
    step_m: float = 0.14,
    parts: Optional[List[dict]] = None,
) -> np.ndarray:
    s = max(0.04, float(step_m))
    sz = _as_np(size_xyz, np.float64).reshape(-1)
    if not parts:
        nx = max(1, int(round(float(sz[0]) / s)))
        ny = max(1, int(round(float(sz[1]) / s)))
        nz = max(1, int(round(float(sz[2]) / s)))
        return np.ones((nx, ny, nz), dtype=np.uint8)

    boxes = []
    for p in parts:
        off = _as_np(p.get("offset", (0.0, 0.0, 0.0)), np.float32)
        he = _as_np(p.get("half_extents", (0.1, 0.1, 0.1)), np.float32)
        boxes.append((off - he, off + he))
    mn = np.min([b[0] for b in boxes], axis=0)
    mx = np.max([b[1] for b in boxes], axis=0)
    dims = np.maximum(1, np.rint((mx - mn) / s).astype(int))
    grid = np.zeros(tuple(dims.tolist()), dtype=np.uint8)
    for b0, b1 in boxes:
        i0 = np.clip(np.floor((b0 - mn) / s).astype(int), 0, dims - 1)
        i1 = np.clip(np.ceil((b1 - mn) / s).astype(int), i0 + 1, dims)
        grid[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] = 1
    return grid


def build_architecture_shell(
    kind: str,
    width_m: float,
    ceiling_m: float,
    depth_m: float = 1.15,
    length_m: float = 2.2,
    step_m: float = 0.15,
) -> Tuple[np.ndarray, Tuple[int, int, int], Tuple[int, int, int]]:
    s = max(0.05, float(step_m))
    w = max(2, int(round(width_m / s)))
    h = max(3, int(round(ceiling_m / s)))
    d = max(2, int(round(depth_m / s)))
    ln = max(w + 2, int(round(length_m / s)))

    if kind == "u_landing_180":
        # Два параллельных лестничных марша шириной w, разделённые перилами (1 воксель), + площадка глубиной d с потолком h
        wall_gap = 1
        gx, gy, gz = 2 * w + wall_gap + 2, h + 2, ln + d + 2
        host = np.ones((gx, gy, gz), dtype=np.uint8)
        host[1:1+w, 1:1+h, 1:1+ln+d] = 0
        host[1+w+wall_gap:1+2*w+wall_gap, 1:1+h, 1:1+ln+d] = 0
        host[1:1+2*w+wall_gap, 1:1+h, 1+ln:1+ln+d] = 0
        return host, (1, 1, 1), (1 + w + wall_gap, 1, 1)

    if kind == "l_turn_90":
        gx, gy, gz = ln + w + 2, h + 2, ln + d + 2
        host = np.ones((gx, gy, gz), dtype=np.uint8)
        host[1:1+w, 1:1+h, 1:1+ln+d] = 0
        host[1:1+ln+w, 1:1+h, 1+ln:1+ln+d] = 0
        return host, (1, 1, 1), (1 + ln - 2, 1, 1 + ln)

    gx, gy, gz = w + 2, h + 2, ln + 2
    host = np.ones((gx, gy, gz), dtype=np.uint8)
    host[1:1+w, 1:1+h, 1:1+ln] = 0
    return host, (1, 1, 1), (1, 1, max(1, ln - 2))


def solve_insertion_constrained(
    host_grid: Any,
    piece_grid: Any,
    start_pos: Tuple[int, int, int],
    goal_pos: Tuple[int, int, int],
    require_horizontal_ends: bool = True,
    prefer_gpu: bool = True,
) -> dict:
    """
    Честный 6-DOF планировщик проноса на чистом numpy (с опциональным CUDA-ускорением, если torch установлен):
    в отличие от свободной сборки мелкой детали, здесь нельзя на старте 'телепортировать' 2-метровый диван
    сразу в вертикальную позу — стартовать и финишировать на марше можно только в горизонтальной/боковой
    ориентации (где вертикальный габарит Y не максимален), а вставать 'свечкой' приходится честно по ходу
    движения внутри площадки!
    """
    t0 = time.perf_counter()
    host = (_as_np(host_grid, np.float32) > 0).astype(np.float32)
    piece = _as_np(piece_grid, np.uint8)
    use_gpu = bool(prefer_gpu and _HAS_TORCH and _torch.cuda.is_available())
    dev_name = "cuda" if use_gpu else "cpu_numpy"
    host_t = _torch.from_numpy(host[None, None]).to("cuda") if use_gpu else None

    states, transitions = _build_strict_so3_graph(piece)
    free_pose = [_compute_free_map(host, host_t, st["mask"], use_gpu) for st in states]
    for edge_list in transitions.values():
        for ed in edge_list:
            ed["free_swept"] = _compute_free_map(host, host_t, ed["swept_mask"], use_gpu)

    max_dim = max(piece.shape)
    min_dim = min(piece.shape)
    # Горизонтальные/боковые состояния — те, где высота (ось Y = shape[1]) меньше максимальной длины объекта
    if require_horizontal_ends and max_dim > min_dim:
        allowed_end_ris = {ri for ri, st in enumerate(states) if st["mask"].shape[1] < max_dim}
    else:
        allowed_end_ris = set(range(len(states)))

    sx, sy, sz = int(start_pos[0]), int(start_pos[1]), int(start_pos[2])
    gx, gy, gz = int(goal_pos[0]), int(goal_pos[1]), int(goal_pos[2])
    q: deque = deque()
    parent: Dict[Tuple[int, int, int, int], Tuple[Optional[Tuple[int, int, int, int]], str]] = {}
    for ri in sorted(allowed_end_ris):
        fm = free_pose[ri]
        if sx < fm.shape[0] and sy < fm.shape[1] and sz < fm.shape[2] and fm[sx, sy, sz]:
            st_k = (ri, sx, sy, sz)
            parent[st_k] = (None, "START_CARRY")
            q.append(st_k)

    goal_st, explored = None, 0
    shifts = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    while q:
        cur = q.popleft()
        explored += 1
        ri, cx, cy, cz = cur
        if (cx, cy, cz) == (gx, gy, gz) and ri in allowed_end_ris:
            goal_st = cur
            break
        fm = free_pose[ri]
        for dx, dy, dz in shifts:
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            if 0 <= nx < fm.shape[0] and 0 <= ny < fm.shape[1] and 0 <= nz < fm.shape[2] and fm[nx, ny, nz]:
                nst = (ri, nx, ny, nz)
                if nst not in parent:
                    parent[nst] = (cur, "SHIFT")
                    q.append(nst)

        mn_from = states[ri]["min_rel"]
        piv_x, piv_y, piv_z = cx - int(mn_from[0]), cy - int(mn_from[1]), cz - int(mn_from[2])
        for ed in transitions[ri]:
            nr = ed["to"]
            nfm, mn_to = free_pose[nr], states[nr]["min_rel"]
            rx, ry, rz = piv_x + int(mn_to[0]), piv_y + int(mn_to[1]), piv_z + int(mn_to[2])
            if not (0 <= rx < nfm.shape[0] and 0 <= ry < nfm.shape[1] and 0 <= rz < nfm.shape[2] and nfm[rx, ry, rz]):
                continue
            sfm, smn = ed["free_swept"], ed["swept_min_rel"]
            ax, ay, az = piv_x + int(smn[0]), piv_y + int(smn[1]), piv_z + int(smn[2])
            if 0 <= ax < sfm.shape[0] and 0 <= ay < sfm.shape[1] and 0 <= az < sfm.shape[2] and sfm[ax, ay, az]:
                nst = (nr, rx, ry, rz)
                if nst not in parent:
                    parent[nst] = (cur, f"ROT_{ed['axis']}_{ed['deg']:+d}")
                    q.append(nst)

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if goal_st is None:
        return {"assemblable": False, "device": dev_name, "explored_states": explored, "elapsed_ms": dt_ms}

    chain, node = [], goal_st
    while node is not None:
        prev_node, act_lbl = parent[node]
        chain.append((node, act_lbl))
        node = prev_node
    chain.reverse()

    keyframes, rot_cnt = [], 0
    for step_i, (st_t, act_l) in enumerate(chain):
        sh_now = list(states[st_t[0]]["mask"].shape)
        if step_i == 0 or act_l.startswith("ROT_") or step_i == len(chain) - 1:
            if act_l.startswith("ROT_"):
                rot_cnt += 1
            keyframes.append({"step": step_i, "action": act_l, "vox_shape_xyz": sh_now, "pos": list(st_t[1:])})
    return {
        "assemblable": True,
        "device": dev_name,
        "unique_orientations": len(states),
        "total_voxel_steps": len(chain) - 1,
        "rotations_required": rot_cnt,
        "explored_states": explored,
        "elapsed_ms": dt_ms,
        "keyframes": keyframes,
    }


def _extract_bool_property(props: Dict[str, Any], key: str) -> Optional[bool]:
    """Извлекает булево свойство из словаря PropertyMemory или обычного dict без хардкода классов."""
    if not props or key not in props:
        return None
    entry = props[key]
    if isinstance(entry, bool):
        return entry
    if isinstance(entry, (int, float)):
        return bool(float(entry) >= 0.5)
    if isinstance(entry, dict):
        status = str(entry.get("status", "")).upper()
        if status == "DEBUNKED":
            return False
        if "value" in entry and isinstance(entry["value"], bool):
            return entry["value"]
        if "prob" in entry:
            return float(entry["prob"]) >= 0.5
    return None


def _point_to_aabb_clearance_xz(
    x: float, z: float, hx: float, hz: float,
    ox: float, oz: float, ohx: float, ohz: float,
) -> float:
    """Знаковый просвет (м) между двумя XZ-AABB: >0 свободно, <0 перекрытие/нехватка просвета."""
    return float(max(abs(x - ox) - (hx + ohx), abs(z - oz) - (hz + ohz)))


def _segment_aabb_min_clearance_xz(
    p0: np.ndarray,
    p1: np.ndarray,
    hx: float,
    hz: float,
    ox: float,
    oz: float,
    ohx: float,
    ohz: float,
    samples: int = 25,
) -> float:
    """Точная оценка минимального знакового просвета XZ-AABB along отрезка p0->p1 (векторизованный numpy)."""
    ts = np.linspace(0.0, 1.0, max(2, int(samples)), dtype=np.float64)
    xs = p0[0] + ts * (p1[0] - p0[0])
    zs = p0[2] + ts * (p1[2] - p0[2])
    dx = np.abs(xs - ox) - (hx + ohx)
    dz = np.abs(zs - oz) - (hz + ohz)
    return float(np.min(np.maximum(dx, dz)))


def _to_xyz(pt: Any, default_y: float = 0.0) -> np.ndarray:
    arr = _as_np(pt, np.float64).reshape(-1)
    if arr.size == 2:
        return np.array([float(arr[0]), float(default_y), float(arr[1])], dtype=np.float64)
    if arr.size >= 3:
        return np.array([float(arr[0]), float(arr[1]), float(arr[2])], dtype=np.float64)
    raise ValueError(f"Expected 2D or 3D point, got shape {arr.shape}")



def _obb_aabb_clearance_xz(
    cx: float,
    cz: float,
    hx: float,
    hz: float,
    yaw_rad: float,
    ox: float,
    oz: float,
    ohx: float,
    ohz: float,
) -> float:
    """Точный 2D SAT signed clearance между OBB (cx, cz, hx, hz, yaw_rad) и AABB (ox, oz, ohx, ohz)."""
    dx = cx - ox
    dz = cz - oz
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    ac, as_ = abs(c), abs(s)
    sep_wx = abs(dx) - (ohx + hx * ac + hz * as_)
    sep_wz = abs(dz) - (ohz + hx * as_ + hz * ac)
    sep_ox = abs(dx * c + dz * s) - (hx + ohx * ac + ohz * as_)
    sep_oz = abs(-dx * s + dz * c) - (hz + ohx * as_ + ohz * ac)
    return max(sep_wx, sep_wz, sep_ox, sep_oz)


def _segment_obb_aabb_min_clearance_xz(
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    hx: float,
    hz: float,
    yaw_rad: float,
    ox: float,
    oz: float,
    ohx: float,
    ohz: float,
) -> float:
    """Минимальный 2D SAT просвет вдоль отрезка start -> goal для повёрнутого OBB."""
    if abs(yaw_rad) < 1e-9:
        return _segment_aabb_min_clearance_xz(start_xyz, goal_xyz, hx, hz, ox, oz, ohx, ohz)
    sx, sz = float(start_xyz[0]), float(start_xyz[2])
    gx, gz = float(goal_xyz[0]), float(goal_xyz[2])
    dist = math.hypot(gx - sx, gz - sz)
    n_samples = max(5, min(256, int(math.ceil(dist / max(0.08, min(hx, hz)))) + 1))
    min_clr = float("inf")
    dx_s, dz_s = gx - sx, gz - sz
    for i in range(n_samples):
        t = i / max(1, n_samples - 1)
        clr = _obb_aabb_clearance_xz(sx + t * dx_s, sz + t * dz_s, hx, hz, yaw_rad, ox, oz, ohx, ohz)
        if clr < min_clr:
            min_clr = clr
            if min_clr < -1e-6:
                return min_clr
    return min_clr


def _mark_obb_aabb_grid_mask(
    mask: np.ndarray,
    xs: np.ndarray,
    zs: np.ndarray,
    hx: float,
    hz: float,
    yaw_rad: float,
    obstacles: List[Dict[str, Any]],
) -> None:
    """Помечает на 2D-сетке (xs, zs) все центры OBB, пересекающие препятствия по 2D SAT."""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    ac, as_ = abs(c), abs(s)
    rx = hx * ac + hz * as_
    rz = hx * as_ + hz * ac
    for obj in obstacles:
        ox, oz = float(obj["pos"][0]), float(obj["pos"][2])
        ohx, ohz = float(obj["half_extents"][0]), float(obj["half_extents"][2])
        ix_idx = np.where(np.abs(xs - ox) < (ohx + rx))[0]
        iz_idx = np.where(np.abs(zs - oz) < (ohz + rz))[0]
        if ix_idx.size == 0 or iz_idx.size == 0:
            continue
        dx = xs[ix_idx][:, None] - ox
        dz = zs[iz_idx][None, :] - oz
        sep_wx = np.abs(dx) - (ohx + rx)
        sep_wz = np.abs(dz) - (ohz + rz)
        sep_ox = np.abs(dx * c + dz * s) - (hx + ohx * ac + ohz * as_)
        sep_oz = np.abs(-dx * s + dz * c) - (hz + ohx * as_ + ohz * ac)
        hit = (sep_wx < 0.0) & (sep_wz < 0.0) & (sep_ox < 0.0) & (sep_oz < 0.0)
        mask[np.ix_(ix_idx, iz_idx)] |= hit


class MentalWorkspace:
    """
    Единое мысленное рабочее поле Правого полушария:
    берёт карту из реального 3D scene_graph.json / памяти робота ИЛИ из описания LLM и крутит объекты в 3D
    на чистом numpy.
    """

    def __init__(self, hemisphere: Any = None):
        self.brain = hemisphere
        self._scene_objects: List[Dict[str, Any]] = []
        self._scene_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._scene_camera_centers: Optional[np.ndarray] = None
        self._scene_property_memory: Any = None
        self._scene_physics_map: Any = None
        self._scene_space_id: Optional[int] = None
        self._scene_scale_m: float = 1.0
        self._scene_scale_source: str = "default"

    # ------------------------------------------------------------------
    # Загрузка реальной 3D-сцены (scene_graph.json) + PropertyMemory + physics_map
    # ------------------------------------------------------------------

    def load_scene_graph(
        self,
        scene_graph_or_objects: Union[str, os.PathLike, Dict[str, Any], Sequence[Dict[str, Any]]],
        property_memory: Any = None,
        physics_map: Any = None,
        space_id: Optional[int] = None,
        scale_m: Union[float, str, None] = None,
    ) -> Dict[str, Any]:
        """
        Загружает реальную 3D-сцену (путь к scene_graph.json, распарсенный dict или список объектов)
        в MentalWorkspace. Свойства объектов (solid/passable/movable/supportive) берутся
        из PropertyMemory / inline-свойств объекта, затем из канонических priors, затем из
        универсального геометрического дефолта.
        """
        if isinstance(scene_graph_or_objects, (str, os.PathLike)):
            with open(scene_graph_or_objects, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = scene_graph_or_objects

        raw_for_scale = raw_objects_from_scene(data)
        scale, scale_source = resolve_scene_scale(scale_m, raw_for_scale)

        if isinstance(data, dict):
            raw_objs = data.get("objects", [])
            cams = data.get("camera_centers_xyz")
            self._scene_camera_centers = (
                _as_np(cams, np.float64) * scale if cams and len(cams) > 0 else None
            )
            if space_id is None and "space_id" in data:
                space_id = int(data["space_id"])
        else:
            raw_objs = list(data)
            self._scene_camera_centers = None

        pm = property_memory if property_memory is not None else getattr(self.brain, "property_memory", None)
        ph = physics_map if physics_map is not None else getattr(self.brain, "physics_map", None)
        sid = (
            int(space_id)
            if space_id is not None
            else int(getattr(self.brain, "current_space_id", 1))
        )

        self._scene_property_memory = pm
        self._scene_physics_map = ph
        self._scene_space_id = sid
        self._scene_scale_m = scale
        self._scene_scale_source = scale_source

        parsed: List[Dict[str, Any]] = []
        pts_min: List[np.ndarray] = []
        pts_max: List[np.ndarray] = []

        for idx, obj in enumerate(raw_objs):
            oid = str(obj.get("id", f"obj_{idx}"))
            label = str(obj.get("label", obj.get("cls", "object")))

            raw_pos = obj.get("pos")
            if raw_pos is None:
                raw_pos = obj.get("xyz", obj.get("center", obj.get("coords", [0.0, 0.0, 0.0])))
            pos = _as_np(raw_pos, np.float64).reshape(3) * scale

            if "size" in obj and obj["size"] is not None:
                size = np.abs(_as_np(obj["size"], np.float64).reshape(3)) * scale
            elif "bbox" in obj and obj["bbox"] is not None:
                size = np.abs(_as_np(obj["bbox"], np.float64).reshape(3)) * scale
            elif "extents" in obj and obj["extents"] is not None:
                size = np.abs(_as_np(obj["extents"], np.float64).reshape(3)) * scale
            elif "half_extents" in obj and obj["half_extents"] is not None:
                size = np.abs(_as_np(obj["half_extents"], np.float64).reshape(3)) * (2.0 * scale)
            else:
                size = np.array([0.1, 0.1, 0.1], dtype=np.float64) * scale

            size = np.maximum(size, 1e-4)
            he = 0.5 * size

            # Читаем свойства из PropertyMemory (если есть) + inline-свойств объекта (без хардкода классов)
            eff_props: Dict[str, Any] = {}
            if pm is not None and hasattr(pm, "get_effective_properties"):
                eff_props.update(pm.get_effective_properties(oid, label, max_lod="L2"))
            if isinstance(obj.get("properties"), dict):
                eff_props.update(obj["properties"])
            for inline_key in ("solid", "passable", "movable", "supportive"):
                if inline_key in obj and inline_key not in eff_props:
                    eff_props[inline_key] = obj[inline_key]

            p_passable = _extract_bool_property(eff_props, "passable")
            p_solid = _extract_bool_property(eff_props, "solid")
            p_movable = _extract_bool_property(eff_props, "movable")
            p_supportive = _extract_bool_property(eff_props, "supportive")

            # Универсальный масштаб-инвариантный геометрический дефолт
            passable = bool(p_passable) if p_passable is not None else (p_solid is False)
            if p_solid is not None:
                solid = bool(p_solid) and not (p_passable is True)
            else:
                solid = not passable
            if p_movable is not None:
                movable = bool(p_movable)
            else:
                movable = infer_movable_prior(label, size)
            if p_supportive is not None:
                supportive = bool(p_supportive)
            else:
                # Геометрический дефолт: горизонтальная площадка >= 0.5 * (высота^2)
                supportive = bool(solid and (size[0] * size[2] >= 0.5 * (size[1] ** 2)))

            parsed.append({
                "id": oid,
                "label": label,
                "pos": pos,
                "size": size,
                "half_extents": he,
                "min_xyz": pos - he,
                "max_xyz": pos + he,
                "solid": solid,
                "passable": passable,
                "movable": movable,
                "supportive": supportive,
            })
            pts_min.append(pos - he)
            pts_max.append(pos + he)

        if self._scene_camera_centers is not None and len(self._scene_camera_centers) > 0:
            pts_min.append(self._scene_camera_centers.min(axis=0))
            pts_max.append(self._scene_camera_centers.max(axis=0))

        if pts_min:
            self._scene_bounds = (
                np.min(np.vstack(pts_min), axis=0),
                np.max(np.vstack(pts_max), axis=0),
            )
        else:
            self._scene_bounds = (np.zeros(3, dtype=np.float64), np.ones(3, dtype=np.float64))

        self._scene_objects = parsed
        return {
            "loaded": len(parsed),
            "blocking": sum(1 for o in parsed if o["solid"] and not o["passable"]),
            "passable": sum(1 for o in parsed if o["passable"] or not o["solid"]),
            "movable": sum(1 for o in parsed if o["movable"]),
            "supportive": sum(1 for o in parsed if o["supportive"]),
            "space_id": sid,
            "scale_m": scale,
            "scale_source": scale_source,
            "bounds_min": [round(float(v), 4) for v in self._scene_bounds[0]],
            "bounds_max": [round(float(v), 4) for v in self._scene_bounds[1]],
        }

    def export_scene_payload(self) -> Dict[str, Any]:
        """JSON-serialisable metric snapshot of the currently loaded scene."""
        objects = []
        for obj in self._scene_objects:
            objects.append({
                "id": str(obj["id"]),
                "label": str(obj["label"]),
                "pos": [float(x) for x in obj["pos"]],
                "size": [float(x) for x in obj["size"]],
                "solid": bool(obj["solid"]),
                "passable": bool(obj["passable"]),
                "movable": bool(obj["movable"]),
                "supportive": bool(obj["supportive"]),
            })
        cams = None
        if self._scene_camera_centers is not None:
            cams = np.asarray(self._scene_camera_centers, dtype=np.float64).tolist()
        bounds = None
        if self._scene_bounds is not None:
            bounds = {
                "min": [float(v) for v in self._scene_bounds[0]],
                "max": [float(v) for v in self._scene_bounds[1]],
            }
        return {
            "space_id": self._scene_space_id,
            "scale_m": float(self._scene_scale_m),
            "scale_source": str(self._scene_scale_source),
            "objects": objects,
            "camera_centers_xyz": cams,
            "bounds": bounds,
        }

    def restore_scene_payload(
        self,
        payload: Dict[str, Any],
        property_memory: Any = None,
        physics_map: Any = None,
    ) -> Dict[str, Any]:
        """Restore a previously persisted metric scene without re-applying scale."""
        objects = []
        for obj in payload.get("objects") or []:
            restored = dict(obj)
            restored["xyz"] = obj.get("pos", obj.get("xyz", [0.0, 0.0, 0.0]))
            objects.append(restored)
        data: Dict[str, Any] = {"objects": objects}
        if payload.get("camera_centers_xyz"):
            data["camera_centers_xyz"] = payload["camera_centers_xyz"]
        if payload.get("space_id") is not None:
            data["space_id"] = int(payload["space_id"])
        meta = self.load_scene_graph(
            data,
            property_memory=property_memory,
            physics_map=physics_map,
            space_id=payload.get("space_id"),
            scale_m=1.0,
        )
        if payload.get("scale_m") is not None:
            self._scene_scale_m = float(payload["scale_m"])
            meta["scale_m"] = float(payload["scale_m"])
        if payload.get("scale_source"):
            self._scene_scale_source = str(payload["scale_source"])
            meta["scale_source"] = str(payload["scale_source"])
        return meta

    def _refresh_scene_properties(self) -> None:
        """Обновляет свойства уже загруженных объектов из PropertyMemory, если память менялась."""
        pm = self._scene_property_memory or getattr(self.brain, "property_memory", None)
        if pm is None or not hasattr(pm, "get_effective_properties"):
            return
        for obj in self._scene_objects:
            eff_props = pm.get_effective_properties(obj["id"], obj["label"], max_lod="L2")
            if not eff_props:
                continue
            p_passable = _extract_bool_property(eff_props, "passable")
            p_solid = _extract_bool_property(eff_props, "solid")
            p_movable = _extract_bool_property(eff_props, "movable")
            p_supportive = _extract_bool_property(eff_props, "supportive")

            if p_passable is not None or p_solid is not None:
                passable = bool(p_passable) if p_passable is not None else (p_solid is False)
                solid = (bool(p_solid) and not (p_passable is True)) if p_solid is not None else (not passable)
                obj["passable"] = passable
                obj["solid"] = solid
            if p_movable is not None:
                obj["movable"] = bool(p_movable)
            if p_supportive is not None:
                obj["supportive"] = bool(p_supportive)

    # ------------------------------------------------------------------
    # Построение 3D-сетки из памяти core.instances (legacy API)
    # ------------------------------------------------------------------

    def build_room_grid_from_memory(
        self,
        room_size_m: Tuple[float, float, float] = (4.0, 2.6, 4.0),
        step_m: float = 0.16,
    ) -> np.ndarray:
        """
        Строит 3D-сетку препятствий прямо из живой памяти Правого полушария (core.instances текущего помещения),
        чтобы робот мог мысленно пронести предмет между реальной мебелью и стенами комнаты!
        """
        s = max(0.05, float(step_m))
        rx, ry, rz = [max(4, int(round(v / s))) for v in room_size_m]
        grid = np.zeros((rx + 2, ry + 2, rz + 2), dtype=np.uint8)
        # Стены, пол и потолок комнаты
        grid[0, :, :] = 1; grid[-1, :, :] = 1
        grid[:, 0, :] = 1; grid[:, -1, :] = 1
        grid[:, :, 0] = 1; grid[:, :, -1] = 1

        if self.brain is None or not hasattr(self.brain, "core"):
            return grid

        cx_off, cz_off = room_size_m[0] * 0.5, room_size_m[2] * 0.5
        for iid, inst in self.brain.core.instances.items():
            if iid == self.brain.self_id or getattr(inst, "vis_state", 1) == 3:
                continue
            mn = np.array([
                inst.coords[0] + cx_off - inst.half_extents[0],
                inst.coords[1] - inst.half_extents[1],
                inst.coords[2] + cz_off - inst.half_extents[2],
            ])
            mx = np.array([
                inst.coords[0] + cx_off + inst.half_extents[0],
                inst.coords[1] + inst.half_extents[1],
                inst.coords[2] + cz_off + inst.half_extents[2],
            ])
            i0 = np.clip(np.floor(mn / s).astype(int) + 1, 1, [rx, ry, rz])
            i1 = np.clip(np.ceil(mx / s).astype(int) + 1, i0, [rx + 1, ry + 1, rz + 1])
            grid[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] = 1
        return grid

    # ------------------------------------------------------------------
    # Реальная 3D-навигация и 3D-пронос по загруженному scene_graph.json
    # ------------------------------------------------------------------

    def _classify_scene_obstacles(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        height_m: Optional[float],
        allow_push_movable: bool,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        hard_obs: List[Dict[str, Any]] = []
        movable_obs: List[Dict[str, Any]] = []
        passable_obs: List[Dict[str, Any]] = []
        y_lo = min(float(start_xyz[1]), float(goal_xyz[1]))
        y_hi = y_lo + float(height_m) if height_m is not None else None
        for obj in self._scene_objects:
            if y_hi is not None:
                if obj["max_xyz"][1] < y_lo or obj["min_xyz"][1] > y_hi:
                    continue
            if obj["passable"] or not obj["solid"]:
                passable_obs.append(obj)
            elif obj["movable"] and allow_push_movable:
                movable_obs.append(obj)
            else:
                hard_obs.append(obj)
        return hard_obs, movable_obs, passable_obs

    def _check_direct_segment(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        hx: float,
        hz: float,
        hard_obs: List[Dict[str, Any]],
        movable_obs: List[Dict[str, Any]],
        passable_obs: List[Dict[str, Any]],
        yaw_rad: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], float, bool]:
        direct_collisions: List[Dict[str, Any]] = []
        direct_movable: List[Dict[str, Any]] = []
        passed_passable: List[str] = []
        direct_min_clr = float("inf")

        for obj in hard_obs:
            clr = _segment_obb_aabb_min_clearance_xz(
                start_xyz, goal_xyz, hx, hz, yaw_rad,
                float(obj["pos"][0]), float(obj["pos"][2]),
                float(obj["half_extents"][0]), float(obj["half_extents"][2]),
            )
            if clr < direct_min_clr:
                direct_min_clr = clr
            if clr < 0.0:
                direct_collisions.append({
                    "obj_id": obj["id"], "label": obj["label"],
                    "clearance_m": round(clr, 4), "movable": False, "can_push": False,
                })

        for obj in movable_obs:
            clr = _segment_obb_aabb_min_clearance_xz(
                start_xyz, goal_xyz, hx, hz, yaw_rad,
                float(obj["pos"][0]), float(obj["pos"][2]),
                float(obj["half_extents"][0]), float(obj["half_extents"][2]),
            )
            if clr < 0.0:
                direct_movable.append({
                    "obj_id": obj["id"], "label": obj["label"],
                    "clearance_m": round(clr, 4), "movable": True, "can_push": True,
                })

        for obj in passable_obs:
            clr = _segment_obb_aabb_min_clearance_xz(
                start_xyz, goal_xyz, hx, hz, yaw_rad,
                float(obj["pos"][0]), float(obj["pos"][2]),
                float(obj["half_extents"][0]), float(obj["half_extents"][2]),
            )
            if clr < 0.0:
                passed_passable.append(obj["id"])

        direct_collisions.sort(key=lambda d: (d["clearance_m"], d["obj_id"]))
        direct_movable.sort(key=lambda d: (d["clearance_m"], d["obj_id"]))
        direct_clear = (len(direct_collisions) == 0 and len(direct_movable) == 0)
        return direct_collisions, direct_movable, passed_passable, direct_min_clr, direct_clear

    def _run_astar_detour(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        hx: float,
        hz: float,
        grid_step_m: Optional[float],
        hard_obs: List[Dict[str, Any]],
        movable_obs: List[Dict[str, Any]],
        passable_obs: List[Dict[str, Any]],
        passed_passable: List[str],
        default_min_clr: float,
        yaw_rad: float = 0.0,
    ) -> Tuple[List[List[float]], bool, float, List[Dict[str, Any]], List[str]]:
        if self._scene_bounds is not None:
            bmin = np.minimum(self._scene_bounds[0], np.minimum(start_xyz, goal_xyz))
            bmax = np.maximum(self._scene_bounds[1], np.maximum(start_xyz, goal_xyz))
        else:
            bmin = np.minimum(start_xyz, goal_xyz)
            bmax = np.maximum(start_xyz, goal_xyz)

        margin = max(hx, hz) * 2.0 + 0.15 * self._scene_scale_m
        x_min, x_max = float(bmin[0] - margin), float(bmax[0] + margin)
        z_min, z_max = float(bmin[2] - margin), float(bmax[2] + margin)
        span = max(x_max - x_min, z_max - z_min, 1e-3)

        step = max(1e-3, float(grid_step_m)) if grid_step_m is not None else max(span / 64.0, min(hx, hz) * 0.35, 1e-3)
        nx = max(4, min(96, int(math.ceil((x_max - x_min) / step)) + 1))
        nz = max(4, min(96, int(math.ceil((z_max - z_min) / step)) + 1))
        step_x = (x_max - x_min) / max(1, nx - 1)
        step_z = (z_max - z_min) / max(1, nz - 1)
        xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
        zs = np.linspace(z_min, z_max, nz, dtype=np.float64)

        blocked = np.zeros((nx, nz), dtype=bool)
        _mark_obb_aabb_grid_mask(blocked, xs, zs, hx, hz, yaw_rad, hard_obs)

        push_mask = np.zeros((nx, nz), dtype=bool)
        _mark_obb_aabb_grid_mask(push_mask, xs, zs, hx, hz, yaw_rad, movable_obs)

        sx = int(np.clip(round((start_xyz[0] - x_min) / max(1e-9, step_x)), 0, nx - 1))
        sz = int(np.clip(round((start_xyz[2] - z_min) / max(1e-9, step_z)), 0, nz - 1))
        gx = int(np.clip(round((goal_xyz[0] - x_min) / max(1e-9, step_x)), 0, nx - 1))
        gz = int(np.clip(round((goal_xyz[2] - z_min) / max(1e-9, step_z)), 0, nz - 1))

        start_hard_blocked = any(
            _obb_aabb_clearance_xz(
                float(start_xyz[0]), float(start_xyz[2]), hx, hz, yaw_rad,
                float(o["pos"][0]), float(o["pos"][2]),
                float(o["half_extents"][0]), float(o["half_extents"][2]),
            ) < 0.0
            for o in hard_obs
        )
        goal_hard_blocked = any(
            _obb_aabb_clearance_xz(
                float(goal_xyz[0]), float(goal_xyz[2]), hx, hz, yaw_rad,
                float(o["pos"][0]), float(o["pos"][2]),
                float(o["half_extents"][0]), float(o["half_extents"][2]),
            ) < 0.0
            for o in hard_obs
        )

        if start_hard_blocked or goal_hard_blocked or blocked[sx, sz] or blocked[gx, gz]:
            return [], False, default_min_clr, [], passed_passable

        diag_cost = math.hypot(step_x, step_z)
        nbrs = (
            (1, 0, step_x), (-1, 0, step_x), (0, 1, step_z), (0, -1, step_z),
            (1, 1, diag_cost), (1, -1, diag_cost), (-1, 1, diag_cost), (-1, -1, diag_cost),
        )
        g_score: Dict[Tuple[int, int], float] = {(sx, sz): 0.0}
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sx, sz): None}
        h0 = math.hypot((gx - sx) * step_x, (gz - sz) * step_z)
        open_heap: List[Tuple[float, float, int, int]] = [(h0, 0.0, sx, sz)]
        closed: set = set()
        reached = False

        while open_heap:
            _, g_cur, cx, cz = heapq.heappop(open_heap)
            if (cx, cz) in closed:
                continue
            closed.add((cx, cz))
            if (cx, cz) == (gx, gz):
                reached = True
                break
            for ddx, ddz, base_c in nbrs:
                nx_i, nz_i = cx + ddx, cz + ddz
                if not (0 <= nx_i < nx and 0 <= nz_i < nz):
                    continue
                if blocked[nx_i, nz_i] or (nx_i, nz_i) in closed:
                    continue
                if ddx != 0 and ddz != 0 and (blocked[cx + ddx, cz] or blocked[cx, cz + ddz]):
                    continue
                mult = 6.0 if push_mask[nx_i, nz_i] else 1.0
                ng = g_cur + base_c * mult
                if ng < g_score.get((nx_i, nz_i), float("inf")):
                    g_score[(nx_i, nz_i)] = ng
                    came_from[(nx_i, nz_i)] = (cx, cz)
                    h = math.hypot((gx - nx_i) * step_x, (gz - nz_i) * step_z)
                    heapq.heappush(open_heap, (ng + h, ng, nx_i, nz_i))

        if not reached:
            return [], False, default_min_clr, [], passed_passable

        cells_chain: List[Tuple[int, int]] = []
        cur_c: Optional[Tuple[int, int]] = (gx, gz)
        while cur_c is not None:
            cells_chain.append(cur_c)
            cur_c = came_from[cur_c]
        cells_chain.reverse()

        n_c = len(cells_chain)
        raw_pts = []
        for idx_c, (ix, iz) in enumerate(cells_chain):
            if idx_c == 0:
                raw_pts.append(start_xyz.copy())
            elif idx_c == n_c - 1:
                raw_pts.append(goal_xyz.copy())
            else:
                t = idx_c / max(1, n_c - 1)
                y_v = float(start_xyz[1] + t * (goal_xyz[1] - start_xyz[1]))
                raw_pts.append(np.array([float(xs[ix]), y_v, float(zs[iz])], dtype=np.float64))

        path_xyz = [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)] for p in raw_pts]
        min_path_clr = float("inf")
        seen_push: Dict[str, Dict[str, Any]] = {}
        seen_pass: set = set(passed_passable)
        for p in raw_pts:
            for obj in hard_obs:
                clr = _obb_aabb_clearance_xz(
                    float(p[0]), float(p[2]), hx, hz, yaw_rad,
                    float(obj["pos"][0]), float(obj["pos"][2]),
                    float(obj["half_extents"][0]), float(obj["half_extents"][2]),
                )
                if clr < min_path_clr:
                    min_path_clr = clr
            for obj in movable_obs:
                clr = _obb_aabb_clearance_xz(
                    float(p[0]), float(p[2]), hx, hz, yaw_rad,
                    float(obj["pos"][0]), float(obj["pos"][2]),
                    float(obj["half_extents"][0]), float(obj["half_extents"][2]),
                )
                if clr < 0.0:
                    prev = seen_push.get(obj["id"])
                    if prev is None or clr < prev["clearance_m"]:
                        seen_push[obj["id"]] = {
                            "obj_id": obj["id"], "label": obj["label"],
                            "clearance_m": round(clr, 4), "movable": True, "can_push": True,
                        }
            for obj in passable_obs:
                clr = _obb_aabb_clearance_xz(
                    float(p[0]), float(p[2]), hx, hz, yaw_rad,
                    float(obj["pos"][0]), float(obj["pos"][2]),
                    float(obj["half_extents"][0]), float(obj["half_extents"][2]),
                )
                if clr < 0.0:
                    seen_pass.add(obj["id"])

        pushable_used = sorted(seen_push.values(), key=lambda d: (d["clearance_m"], d["obj_id"]))
        if not math.isfinite(min_path_clr):
            min_path_clr = 999.0
        return path_xyz, True, min_path_clr, pushable_used, sorted(seen_pass)

    def _evaluate_path_physics(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        path_xyz: List[List[float]],
        path_found: bool,
        direct_min_clr: float,
        direct_collisions: List[Dict[str, Any]],
        space_id: Optional[int],
        slope_deg: float,
        cargo_mass_kg: float,
    ) -> Tuple[float, float, bool, List[Dict[str, Any]]]:
        path_len = 0.0
        if path_found and len(path_xyz) >= 2:
            for i in range(1, len(path_xyz)):
                path_len += math.hypot(path_xyz[i][0] - path_xyz[i - 1][0], path_xyz[i][2] - path_xyz[i - 1][2])

        ph = self._scene_physics_map or getattr(self.brain, "physics_map", None)
        sid = int(space_id) if space_id is not None else int(self._scene_space_id or 1)
        min_mu = 0.30
        if ph is not None:
            sample_pts = path_xyz if path_found and path_xyz else [
                [float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])],
                [float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2])],
            ]
            mus = [float(ph.lookup(ph.key(sid, float(p[0]), float(p[2])), "mu")) for p in sample_pts]
            if mus:
                min_mu = min(mus)

        req_mu = math.tan(math.radians(abs(float(slope_deg)))) + (0.08 if float(cargo_mass_kg) > 5.0 else 0.04)
        slip_risk = bool(min_mu < max(0.11, req_mu))

        bottlenecks: List[Dict[str, Any]] = []
        if not path_found:
            b_entry: Dict[str, Any] = {
                "issue": "3D_GEOMETRY_BLOCKED",
                "clearance_m": round(float(direct_min_clr if math.isfinite(direct_min_clr) else -1.0), 4),
            }
            if direct_collisions:
                b_entry["obj_id"] = direct_collisions[0]["obj_id"]
                b_entry["label"] = direct_collisions[0]["label"]
            bottlenecks.append(b_entry)
        if slip_risk:
            bottlenecks.append({
                "issue": "SLIPPERY_SURFACE",
                "mu": round(float(min_mu), 3),
                "slope_deg": float(slope_deg),
            })
        return path_len, min_mu, slip_risk, bottlenecks

    def _plan_scene_footprint_path_single_yaw(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        hx: float,
        hz: float,
        yaw_deg: float,
        hard_obs: List[Dict[str, Any]],
        movable_obs: List[Dict[str, Any]],
        passable_obs: List[Dict[str, Any]],
        grid_step_m: Optional[float],
        space_id: Optional[int],
        slope_deg: float,
        cargo_mass_kg: float,
        t0: float,
    ) -> Dict[str, Any]:
        yaw_rad = math.radians(float(yaw_deg))
        direct_collisions, direct_movable, passed_passable, direct_min_clr, direct_clear = self._check_direct_segment(
            start_xyz, goal_xyz, hx, hz, hard_obs, movable_obs, passable_obs, yaw_rad=yaw_rad
        )
        straight_dist = float(math.hypot(goal_xyz[0] - start_xyz[0], goal_xyz[2] - start_xyz[2]))
        default_min_clr = direct_min_clr if math.isfinite(direct_min_clr) else 999.0

        # Re-check the straight segment with 2D SAT before accepting it. A colliding
        # direct path must fall through to A* detour instead of returning path_found=True.
        if direct_clear and hard_obs:
            for i in range(0, 33):
                t = i / 32.0
                sx_p = float(start_xyz[0]) + t * (float(goal_xyz[0]) - float(start_xyz[0]))
                sz_p = float(start_xyz[2]) + t * (float(goal_xyz[2]) - float(start_xyz[2]))
                if any(
                    _obb_aabb_clearance_xz(
                        sx_p, sz_p, hx, hz, yaw_rad,
                        float(o["pos"][0]), float(o["pos"][2]),
                        float(o["half_extents"][0]), float(o["half_extents"][2]),
                    ) < 0.0
                    for o in hard_obs
                ):
                    direct_clear = False
                    break

        if direct_clear:
            n_pts = max(2, min(20, int(math.ceil(straight_dist / max(0.05, min(hx, hz)))) + 1))
            ts = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
            path_xyz = [
                [
                    round(float(start_xyz[0] + t * (goal_xyz[0] - start_xyz[0])), 4),
                    round(float(start_xyz[1] + t * (goal_xyz[1] - start_xyz[1])), 4),
                    round(float(start_xyz[2] + t * (goal_xyz[2] - start_xyz[2])), 4),
                ]
                for t in ts
            ]
            path_found, min_path_clr, pushable_used = True, default_min_clr, []
        else:
            path_xyz, path_found, min_path_clr, pushable_used, passed_passable = self._run_astar_detour(
                start_xyz, goal_xyz, hx, hz, grid_step_m,
                hard_obs, movable_obs, passable_obs, passed_passable, default_min_clr,
                yaw_rad=yaw_rad,
            )

        path_len, min_mu, slip_risk, bottlenecks = self._evaluate_path_physics(
            start_xyz, goal_xyz, path_xyz, path_found, direct_min_clr, direct_collisions,
            space_id, slope_deg, cargo_mass_kg,
        )
        # Строгая 2D SAT-проверка по точкам пути: если на какой-то точке OBB пересекает hard_obs,
        # маршрут для данного yaw невозможен (независимо от того, как устроен проём).
        if path_found and hard_obs:
            for p in path_xyz:
                px, pz = float(p[0]), float(p[2])
                for o in hard_obs:
                    clr = _obb_aabb_clearance_xz(
                        px, pz, hx, hz, yaw_rad,
                        float(o["pos"][0]), float(o["pos"][2]),
                        float(o["half_extents"][0]), float(o["half_extents"][2]),
                    )
                    if clr < 0.0:
                        path_found = False
                        bottlenecks.append({
                            "issue": "OBB_COLLISION",
                            "obj_id": o["id"],
                            "clearance_m": round(clr, 4),
                        })
                        break
                if not path_found:
                    break


        detour_ratio = (
            (path_len / straight_dist)
            if (path_found and straight_dist > 1e-6)
            else (1.0 if path_found else 0.0)
        )

        return {
            "feasible": bool(path_found and not slip_risk and min_path_clr >= -1e-6 and not any(b.get("issue") == "OBB_COLLISION" for b in bottlenecks)),
            "path_found": path_found,
            "direct_clear": direct_clear,
            "chosen_yaw_deg": float(yaw_deg),
            "min_clearance_m": round(float(min_path_clr if path_found else (direct_min_clr if math.isfinite(direct_min_clr) else -1.0)), 4),
            "direct_clearance_m": round(float(direct_min_clr if math.isfinite(direct_min_clr) else 999.0), 4),
            "path_xyz": path_xyz,
            "path_length_m": round(float(path_len), 4),
            "straight_distance_m": round(float(straight_dist), 4),
            "detour_ratio": round(float(detour_ratio), 3),
            "blocking_obstacles": direct_collisions,
            "pushable_obstacles": pushable_used if path_found else direct_movable,
            "passed_through_passable": sorted(set(passed_passable)),
            "used_push": bool(len(pushable_used) > 0),
            "can_push": bool(len(pushable_used) > 0 or (not direct_collisions and len(direct_movable) > 0)),
            "min_mu": round(float(min_mu), 3),
            "slip_risk": slip_risk,
            "bottlenecks": bottlenecks,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _plan_scene_footprint_path(
        self,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        footprint_hx: float,
        footprint_hz: float,
        height_m: Optional[float] = None,
        grid_step_m: Optional[float] = None,
        allow_push_movable: bool = True,
        space_id: Optional[int] = None,
        slope_deg: float = 0.0,
        cargo_mass_kg: float = 0.0,
        obb_angles_deg: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Детерминированный A* проход/пронос 2D OBB (2*hx x 2*hz, yaw) через реальные 3D AABB сцены."""
        t0 = time.perf_counter()
        self._refresh_scene_properties()
        hx = max(1e-4, float(footprint_hx))
        hz = max(1e-4, float(footprint_hz))

        hard_obs, movable_obs, passable_obs = self._classify_scene_obstacles(
            start_xyz, goal_xyz, height_m, allow_push_movable
        )

        if obb_angles_deg is not None:
            angles = [float(a) for a in obb_angles_deg]
        elif abs(hx - hz) > 1e-4:
            angles = [0.0, 90.0, 45.0, 135.0]
        else:
            angles = [0.0]

        best_res: Optional[Dict[str, Any]] = None
        for yaw_deg in angles:
            res = self._plan_scene_footprint_path_single_yaw(
                start_xyz, goal_xyz, hx, hz, yaw_deg,
                hard_obs, movable_obs, passable_obs,
                grid_step_m, space_id, slope_deg, cargo_mass_kg, t0,
            )
            if best_res is None:
                best_res = res
            if res["feasible"]:
                if not best_res["feasible"] or (res["direct_clear"] and not best_res["direct_clear"]) or res["path_length_m"] < best_res["path_length_m"]:
                    best_res = res
                if res["direct_clear"]:
                    break
            elif not best_res["feasible"] and res["min_clearance_m"] > best_res["min_clearance_m"]:
                best_res = res

        assert best_res is not None
        best_res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return best_res



    def imagine_scene_walk(
        self,
        start_xyz: Any,
        goal_xyz: Any,
        agent_radius_m: float = 0.25,
        agent_height_m: Optional[float] = None,
        grid_step_m: Optional[float] = None,
        allow_push_movable: bool = True,
        space_id: Optional[int] = None,
        slope_deg: float = 0.0,
        cargo_mass_kg: float = 0.0,
    ) -> Dict[str, Any]:
        """Мысленный проход агента от start_xyz до goal_xyz по загруженной 3D-сцене."""
        s = _to_xyz(start_xyz)
        g = _to_xyz(goal_xyz)
        r = max(1e-4, float(agent_radius_m))
        res = self._plan_scene_footprint_path(
            start_xyz=s,
            goal_xyz=g,
            footprint_hx=r,
            footprint_hz=r,
            height_m=agent_height_m,
            grid_step_m=grid_step_m,
            allow_push_movable=allow_push_movable,
            space_id=space_id,
            slope_deg=slope_deg,
            cargo_mass_kg=cargo_mass_kg,
        )
        res["mode"] = "scene_3d_walk"
        return res

    def _imagine_scene_carry_3d(
        self,
        obj_size: Any,
        start_xyz: Any,
        goal_xyz: Any,
        allow_tilt: bool = True,
        allow_push_movable: bool = True,
        grid_step_m: Optional[float] = None,
        space_id: Optional[int] = None,
        slope_deg: float = 0.0,
        cargo_mass_kg: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Мысленный перенос 3D-объекта заданных габаритов [dx, dy, dz] от start_xyz до goal_xyz
        по реальной 3D-сцене: проверяет прямой пронос, поворот на 90° (YAW_90) и при allow_tilt=True
        повороты на бок (ROLL_90 / PITCH_90). При невозможности честно возвращает clearance_m < 0
        и мешающий obj_id.
        """
        t0 = time.perf_counter()
        sz = np.abs(_as_np(obj_size, np.float64).reshape(3))
        dx, dy, dz = float(sz[0]), float(sz[1]), float(sz[2])
        s = _to_xyz(start_xyz)
        g = _to_xyz(goal_xyz)

        # Кандидаты ориентаций (имя, yaw_deg, fx, fy, fz, rotations_required)
        candidates: List[Tuple[str, int, float, float, float, int]] = [
            ("STRAIGHT", 0, dx, dy, dz, 0),
            ("YAW_90", 90, dz, dy, dx, 1),
        ]
        if allow_tilt:
            candidates.extend([
                ("ROLL_90", 0, dy, dx, dz, 1),
                ("PITCH_90", 0, dx, dz, dy, 1),
                ("ROLL_90_YAW_90", 90, dz, dx, dy, 2),
                ("PITCH_90_YAW_90", 90, dy, dz, dx, 2),
            ])

        seen_dims: set = set()
        trials: List[Tuple[str, int, int, Dict[str, Any]]] = []
        best_pass: Optional[Tuple[str, int, int, Dict[str, Any]]] = None

        for orient_name, yaw_deg, fx, fy, fz, rots in candidates:
            sig = (round(fx, 4), round(fy, 4), round(fz, 4))
            if sig in seen_dims and orient_name != "STRAIGHT":
                continue
            seen_dims.add(sig)

            res = self._plan_scene_footprint_path(
                start_xyz=s,
                goal_xyz=g,
                footprint_hx=0.5 * fx,
                footprint_hz=0.5 * fz,
                height_m=None,  # 2.5D консервативная проверка по XZ + габаритам объекта
                grid_step_m=grid_step_m,
                allow_push_movable=allow_push_movable,
                space_id=space_id,
                slope_deg=slope_deg,
                cargo_mass_kg=cargo_mass_kg,
            )
            trials.append((orient_name, yaw_deg, rots, res))
            if res["path_found"] and bool(res.get("feasible", True)) and best_pass is None:
                best_pass = (orient_name, yaw_deg, rots, res)
                if orient_name == "STRAIGHT":
                    break

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if best_pass is not None:
            orient_name, yaw_deg, rots, res = best_pass
            chosen_yaw = float(res.get("chosen_yaw_deg") or 0.0)
            effective_yaw = int(round((yaw_deg + chosen_yaw) % 180))
            fits_straight = (orient_name == "STRAIGHT" and abs(chosen_yaw) < 1e-3)
            rotation_required = not fits_straight
            rotations_required = int(rots) + (1 if abs(chosen_yaw) >= 1e-3 else 0)
            best_orientation = (
                "YAW_90"
                if (orient_name == "STRAIGHT" and effective_yaw == 90)
                else (orient_name if abs(chosen_yaw) < 1e-3 else f"{orient_name}_YAW_{effective_yaw}")
            )
            return {
                "chosen_yaw_deg": chosen_yaw,
                "can_pass": bool(res["feasible"]),
                "path_found": True,
                "fits_straight": fits_straight,
                "rotation_required": rotation_required,
                "rotations_required": rotations_required,
                "best_orientation": best_orientation,
                "yaw_deg": effective_yaw,
                "clearance_m": res["min_clearance_m"],
                "min_clearance_m": res["min_clearance_m"],
                "path_xyz": res["path_xyz"],
                "path_length_m": res["path_length_m"],
                "blocking_obstacles": [],
                "pushable_obstacles": res["pushable_obstacles"],
                "passed_through_passable": res["passed_through_passable"],
                "used_push": res["used_push"],
                "can_push": res["can_push"],
                "min_mu": res["min_mu"],
                "slip_risk": res["slip_risk"],
                "bottlenecks": res["bottlenecks"],
                "solver": "scene_3d_numpy",
                "elapsed_ms": dt_ms,
            }

        # Ни одна ориентация не прошла: выбираем наименее перекрываемую попытку и честно указываем obj_id + clearance_m < 0
        best_fail = max(trials, key=lambda item: item[3]["min_clearance_m"])
        orient_name, yaw_deg, rots, res = best_fail
        blocking = res["blocking_obstacles"]
        clr_val = float(res["min_clearance_m"])
        if clr_val >= 0.0:
            # Если путь заблокирован в узком месте не на прямой, оцениваем нехватку просвета по ближайшей паре препятствий
            clr_val = -round(min(dx, dz) * 0.5, 4)

        primary_blocker = blocking[0] if blocking else None
        if primary_blocker is None and self._scene_objects:
            # Находим ближайший твёрдый объект к середине маршрута
            mid = 0.5 * (s + g)
            hard = [o for o in self._scene_objects if o["solid"] and not o["passable"]]
            if hard:
                nearest = min(
                    hard,
                    key=lambda o: math.hypot(float(o["pos"][0] - mid[0]), float(o["pos"][2] - mid[2])),
                )
                primary_blocker = {
                    "obj_id": nearest["id"],
                    "label": nearest["label"],
                    "clearance_m": round(clr_val, 4),
                    "movable": bool(nearest["movable"]),
                    "can_push": bool(nearest["movable"]),
                }
                blocking = [primary_blocker]

        return {
            "can_pass": False,
            "path_found": False,
            "fits_straight": False,
            "rotation_required": False,
            "rotations_required": 0,
            "best_orientation": None,
            "yaw_deg": 0,
            "chosen_yaw_deg": None,
            "clearance_m": round(clr_val, 4),
            "min_clearance_m": round(clr_val, 4),
            "blocking_obj_id": primary_blocker["obj_id"] if primary_blocker else None,
            "blocking_obstacles": blocking,
            "pushable_obstacles": res["pushable_obstacles"],
            "passed_through_passable": res["passed_through_passable"],
            "used_push": False,
            "can_push": False,
            "min_mu": res["min_mu"],
            "slip_risk": res["slip_risk"],
            "bottlenecks": res["bottlenecks"],
            "solver": "scene_3d_numpy",
            "elapsed_ms": dt_ms,
        }

    # ------------------------------------------------------------------
    # Универсальные публичные фасады (совместимы с архитектурными и 3D-сценами)
    # ------------------------------------------------------------------

    def imagine_carry_3d(
        self,
        obj_size: Any,
        zone_spec: Optional[dict] = None,
        parts: Optional[List[dict]] = None,
        step_m: float = 0.16,
        prefer_gpu: bool = True,
        start_xyz: Any = None,
        goal_xyz: Any = None,
        allow_tilt: bool = True,
        allow_push_movable: bool = True,
        grid_step_m: Optional[float] = None,
        space_id: Optional[int] = None,
        slope_deg: float = 0.0,
        cargo_mass_kg: float = 0.0,
    ) -> dict:
        # Режим реальной 3D-сцены (scene_graph.json)
        z_spec = zone_spec or {}
        s_xyz = start_xyz if start_xyz is not None else z_spec.get("start_xyz")
        g_xyz = goal_xyz if goal_xyz is not None else z_spec.get("goal_xyz")
        if s_xyz is not None and g_xyz is not None:
            return self._imagine_scene_carry_3d(
                obj_size=obj_size,
                start_xyz=s_xyz,
                goal_xyz=g_xyz,
                allow_tilt=allow_tilt,
                allow_push_movable=allow_push_movable,
                grid_step_m=grid_step_m,
                space_id=space_id if space_id is not None else z_spec.get("space_id"),
                slope_deg=float(z_spec.get("slope_deg", slope_deg)),
                cargo_mass_kg=cargo_mass_kg,
            )

        # Режим архитектурного чертежа (legacy API)
        kind = str(z_spec.get("kind", "straight"))
        w_m = float(z_spec.get("width_m", 1.0))
        h_m = float(z_spec.get("ceiling_m", 2.4))
        d_m = float(z_spec.get("landing_depth_m", w_m))
        sz_tuple = tuple(float(v) for v in _as_np(obj_size, np.float64).reshape(3))

        if kind == "straight" and not parts:
            ap = check_aperture_passage(sz_tuple, (w_m, h_m), allow_tilt=allow_tilt)
            return {"can_pass": ap["can_pass"], "solver": "fast_aperture", "details": ap}

        piece = voxelize_object_coarse(sz_tuple, step_m=step_m, parts=parts)
        len_need = max(float(max(sz_tuple)) + 0.35, 1.8)
        host, s_pos, g_pos = build_architecture_shell(
            kind, width_m=w_m, ceiling_m=h_m, depth_m=d_m, length_m=len_need, step_m=step_m,
        )
        res = solve_insertion_constrained(
            host, piece, start_pos=s_pos, goal_pos=g_pos,
            require_horizontal_ends=(kind in ("u_landing_180", "l_turn_90")),
            prefer_gpu=prefer_gpu,
        )
        return {
            "can_pass": res["assemblable"],
            "solver": f"voxel_so3_{res['device']}",
            "voxel_step_m": step_m,
            "rotations_required": res.get("rotations_required", 0),
            "keyframes": res.get("keyframes", []),
            "elapsed_ms": res["elapsed_ms"],
        }

    def imagine_packing(self, container_whd: Tuple[float, float, float], items: List[dict]) -> dict:
        return pack_objects_in_container(container_whd, items)

    def imagine_route_walk(
        self,
        route_nodes: Optional[List[dict]] = None,
        cargo_size: Optional[Tuple[float, float, float]] = None,
        cargo_parts: Optional[List[dict]] = None,
        cargo_mass_kg: float = 0.0,
        voxel_step_m: float = 0.16,
        prefer_gpu: bool = True,
        start_xyz: Any = None,
        goal_xyz: Any = None,
        agent_radius_m: float = 0.25,
        agent_height_m: Optional[float] = None,
        grid_step_m: Optional[float] = None,
        allow_push_movable: bool = True,
        space_id: Optional[int] = None,
        slope_deg: float = 0.0,
    ) -> dict:
        # Режим реальной 3D-сцены: переданы start_xyz и goal_xyz
        if start_xyz is not None and goal_xyz is not None:
            if cargo_size is not None:
                return self._imagine_scene_carry_3d(
                    obj_size=cargo_size,
                    start_xyz=start_xyz,
                    goal_xyz=goal_xyz,
                    allow_push_movable=allow_push_movable,
                    grid_step_m=grid_step_m,
                    space_id=space_id,
                    slope_deg=slope_deg,
                    cargo_mass_kg=cargo_mass_kg,
                )
            return self.imagine_scene_walk(
                start_xyz=start_xyz,
                goal_xyz=goal_xyz,
                agent_radius_m=agent_radius_m,
                agent_height_m=agent_height_m,
                grid_step_m=grid_step_m,
                allow_push_movable=allow_push_movable,
                space_id=space_id,
                slope_deg=slope_deg,
                cargo_mass_kg=cargo_mass_kg,
            )

        # Режим списка сегментов маршрута (legacy API)
        t0 = time.perf_counter()
        eff_size = cargo_size if cargo_size is not None else (0.55, 1.10, 0.50)
        steps_out, bottlenecks = [], []
        ph = getattr(self.brain, "physics_map", None) if self.brain is not None else self._scene_physics_map

        for idx, node in enumerate(route_nodes or [], start=1):
            name = str(node.get("name", f"segment_{idx}"))
            sid = int(node.get("space_id", idx))
            slope = float(node.get("slope_deg", 0.0))

            recalled = ph.recall(sid) if ph is not None else {}
            if node.get("mu") is not None:
                mu = float(node["mu"])
            elif recalled:
                m_list = [d["mu"]["mean"] for d in recalled.values() if "mu" in d]
                mu = float(min(m_list)) if m_list else 0.30
            else:
                mu = 0.30

            fit = self.imagine_carry_3d(
                eff_size, node, parts=cargo_parts, step_m=voxel_step_m, prefer_gpu=prefer_gpu,
            )
            req_mu = math.tan(math.radians(abs(slope))) + (0.08 if cargo_mass_kg > 5.0 else 0.04)
            slip_risk = mu < max(0.11, req_mu)
            hz = node.get("known_hazard")

            steps_out.append({
                "node": name,
                "can_pass_3d": fit["can_pass"],
                "rotations": fit.get("rotations_required", 0),
                "solver": fit["solver"],
                "mu": round(mu, 3),
                "slip_risk": slip_risk,
            })

            if not fit["can_pass"]:
                bottlenecks.append({"node": name, "issue": "3D_GEOMETRY_BLOCKED", "solver": fit["solver"]})
            if slip_risk:
                bottlenecks.append({"node": name, "issue": "SLIPPERY_SURFACE", "mu": round(mu, 3), "slope_deg": slope})
            if hz:
                bottlenecks.append({"node": name, "issue": "KNOWN_HAZARD", "detail": str(hz)})

        return {
            "feasible": len(bottlenecks) == 0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "steps": steps_out,
            "bottlenecks": bottlenecks,
        }
