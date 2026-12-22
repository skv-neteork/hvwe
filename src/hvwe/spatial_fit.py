import itertools, numpy as np
from typing import List, Optional, Tuple

ORIENT_6 = {
    (0, 1, 2): 'STRAIGHT_UPRIGHT', (2, 1, 0): 'YAW_90_UPRIGHT',
    (1, 0, 2): 'ON_SIDE_ROLL_90',  (1, 2, 0): 'ON_SIDE_ROLL_YAW_90',
    (0, 2, 1): 'TIPPED_PITCH_90',  (2, 0, 1): 'TIPPED_PITCH_YAW_90',
}

def _orients(sz: Tuple[float, float, float], allow_tilt: bool):
    perms = list(ORIENT_6.keys()) if allow_tilt else [(0, 1, 2), (2, 1, 0)]
    seen, out = set(), []
    for p in perms:
        d = (round(float(sz[p[0]]), 4), round(float(sz[p[1]]), 4), round(float(sz[p[2]]), 4))
        if d not in seen:
            seen.add(d); out.append((ORIENT_6[p], d))
    return out

def check_aperture_passage(obj_size: Tuple[float, float, float], gap_wh: Tuple[float, float],
                           allow_tilt: bool = True, part_schema: Optional[List[dict]] = None) -> dict:
    gw, gh = float(gap_wh[0]), float(gap_wh[1])
    fits_straight = (float(obj_size[0]) <= gw and float(obj_size[1]) <= gh)
    best_rot, best_m = None, -1e9
    for lbl, (rx, ry, _) in _orients(obj_size, allow_tilt):
        m = min(gw - rx, gh - ry)
        if m >= 0.0 and m > best_m:
            best_m, best_rot = m, (lbl, rx, ry)
    if best_rot is not None:
        return {'can_pass': True, 'fits_straight': fits_straight, 'method': best_rot[0],
                'cross_section_wh': [best_rot[1], best_rot[2]], 'min_clearance_m': round(float(best_m), 3)}
    diag = float(np.hypot(gw, gh))
    sd = sorted([float(x) for x in obj_size])
    if allow_tilt and sd[1] <= diag - sd[0] * 1.1:
        return {'can_pass': True, 'fits_straight': False, 'method': 'DIAGONAL_TILT_45',
                'min_clearance_m': round(float(diag - sd[0] * 1.1 - sd[1]), 3)}
    if part_schema and len(part_schema) >= 2:
        mt = max(2.0 * min(float(x) for x in pt.get('half_extents', (0.05, 0.05, 0.05))) for pt in part_schema)
        if mt <= min(gw, gh) * 0.45 and sd[1] <= max(gw, gh) * 1.35:
            return {'can_pass': True, 'fits_straight': False, 'method': 'L2_PIVOT_HOOK_AROUND_FRAME',
                    'min_clearance_m': round(float(min(gw, gh) * 0.5 - mt), 3)}
    return {'can_pass': False, 'fits_straight': False, 'method': 'BLOCKED_DISASSEMBLY_REQUIRED'}

def _effective_size(item: dict) -> Tuple[Tuple[float, float, float], bool]:
    raw = [float(x) for x in item['size'][:3]]
    hardness = float(item.get('hardness', 1.0))
    hardness = max(0.0, min(1.0, hardness))
    if hardness >= 0.65:
        return (raw[0], raw[1], raw[2]), False
    # Упругое сжатие мягких тел (сумка, подушка, одежда): максимум до 35% при hardness -> 0
    shrink = 1.0 - 0.35 * (1.0 - hardness)
    return (round(raw[0]*shrink, 4), round(raw[1]*shrink, 4), round(raw[2]*shrink, 4)), True

def _pack_flat(cw: float, ch: float, cd: float, items: List[dict]) -> Optional[List[dict]]:
    vol_c = cw * ch * cd
    if sum(np.prod(_effective_size(it)[0]) for it in items) > vol_c + 1e-6:
        return None
    idx_items = sorted(items, key=lambda x: -(x['size'][0] * x['size'][1] * x['size'][2]))
    orders = list(itertools.permutations(idx_items))[:24] if len(idx_items) <= 4 else [tuple(idx_items)]
    for order in orders:
        placed, anchors, ok_all = [], [(0.0, 0.0, 0.0)], True
        for it in order:
            sz, _was_comp = _effective_size(it)
            allow_t = bool(it.get('allow_tilt', True))
            best_c, best_sc = None, (1e9, 1e9, 1e9)
            for o_lbl, (w, h, d) in _orients(sz, allow_t):
                for (ax, ay, az) in anchors:
                    if (not allow_t and ay > 1e-4) or ax + w > cw + 1e-5 or ay + h > ch + 1e-5 or az + d > cd + 1e-5:
                        continue
                    coll = any(ax < px+pw-1e-5 and ax+w > px+1e-5 and ay < py+ph-1e-5 and ay+h > py+1e-5 and az < pz+pd-1e-5 and az+d > pz+1e-5
                               for (px, py, pz, pw, ph, pd, _, _) in placed)
                    if not coll and (ay, az + d, ax + w) < best_sc:
                        best_sc, best_c = (ay, az + d, ax + w), (ax, ay, az, w, h, d, it['name'], o_lbl)
            if best_c is None:
                ok_all = False; break
            bx, by, bz, bw, bh, bd, _, _ = best_c
            placed.append(best_c)
            for pt in ((bx + bw, by, bz), (bx, by, bz + bd), (bx, by + bh, bz)):
                if pt not in anchors: anchors.append(pt)
            anchors.sort(key=lambda t: (t[1], t[2], t[0]))
        if ok_all:
            return [{'name': nm, 'orientation': lb, 'occupied_whd': [w, h, d],
                     'min_xyz': [round(x0, 3), round(y0, 3), round(z0, 3)], 'nested_inside': []}
                    for (x0, y0, z0, w, h, d, nm, lb) in placed]
    return None

def pack_objects_in_container(container_whd: Tuple[float, float, float], items: List[dict]) -> dict:
    cw, ch, cd = float(container_whd[0]), float(container_whd[1]), float(container_whd[2])
    # 1. Сначала проверяем обычную укладку рядом друг с другом
    flat = _pack_flat(cw, ch, cd, items)
    if flat is not None:
        return {'fits_all': True, 'used_nesting': False, 'layout': flat}

    # 2. Рекурсивная матрёшка: если рядом не влезли, ищем полые предметы с inner_cavity (шкаф, ящик, тумба)!
    hollows = [it for it in items if it.get('inner_cavity')]
    if not hollows:
        return {'fits_all': False, 'used_nesting': False, 'reason': 'NO_SPACE_AND_NO_HOLLOW_CONTAINERS'}

    # Сортируем полые предметы от самых вместительных к меньшим и укладываем мелкие предметы внутрь них рекурсивно
    by_vol = sorted(items, key=lambda x: -(x['size'][0] * x['size'][1] * x['size'][2]))
    outer_items = []
    nested_map = {}  # host_name -> list of nested layouts
    assigned_to_host = {}  # host_name -> list of child item dicts

    for cand in by_vol:
        placed_in_host = False
        # Пробуем вложить cand внутрь любого уже принятого более крупного полого объекта host
        for host in outer_items:
            cav = host.get('inner_cavity')
            if not cav:
                continue
            door_gap = host.get('cavity_door_wh', (cav[0], cav[1]))
            if not check_aperture_passage(tuple(cand['size']), tuple(door_gap), allow_tilt=cand.get('allow_tilt', True))['can_pass']:
                continue
            trial_children = assigned_to_host.get(host['name'], []) + [cand]
            sub_res = pack_objects_in_container(tuple(cav), trial_children)
            if sub_res['fits_all']:
                assigned_to_host[host['name']] = trial_children
                nested_map[host['name']] = sub_res['layout']
                placed_in_host = True
                break
        if not placed_in_host:
            outer_items.append(cand)

    if len(outer_items) < len(items):
        outer_layout = _pack_flat(cw, ch, cd, outer_items)
        if outer_layout is not None:
            for entry in outer_layout:
                entry['nested_inside'] = nested_map.get(entry['name'], [])
            return {'fits_all': True, 'used_nesting': True, 'outer_count': len(outer_items), 'layout': outer_layout}

    return {'fits_all': False, 'used_nesting': False, 'reason': 'GEOMETRY_CONFLICT_EVEN_WITH_NESTING'}
