from typing import Dict, List, Optional
import numpy as np


def describe_rgb(rgb: Optional[np.ndarray]) -> str:
    if rgb is None or len(rgb) < 3 or np.isnan(rgb[0]):
        return ""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(1e-4, mx)
    if mx < 0.22:
        return "чёрный/тёмный"
    if sat < 0.26:
        return "белый/светло-серый" if mx > 0.72 else "серый"
    if r >= g and r >= b:
        if sat < 0.42 and g > 0.45 * r:
            return "коричнево-бежевый"
        return "оранжево-жёлтый" if g > 0.56 * r else "красный/рыжий"
    if g >= r and g >= b:
        return "зелёный"
    return "синий/голубой"


def clean_concept_label(raw_name: str) -> str:
    base = raw_name.split("#")[0].strip().lower()
    if base and base.split()[-1].isdigit():
        base = " ".join(base.split()[:-1])
    ru_map = {
        "person": "человек", "car": "автомобиль", "bench": "скамейка", "umbrella": "зонт",
        "bicycle": "велосипед", "motorcycle": "мотоцикл", "skateboard": "скейтборд",
        "surfboard": "сёрфборд", "airplane": "самолёт", "bird": "птица", "cat": "кошка",
        "dog": "собака", "horse": "лошадь", "sheep": "овца", "cow": "корова",
        "elephant": "слон", "bear": "медведь", "zebra": "зебра", "giraffe": "жираф",
        "sports ball": "мяч", "chair": "стул", "cup": "кружка", "bottle": "бутылка",
        "dining table": "стол", "backpack": "рюкзак", "handbag": "сумка", "book": "книга",
    }
    return ru_map.get(base, base)


def extract_wb_object_rgb(rgb_arr: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                          is_tall: bool = False) -> tuple:
    scene_mean = rgb_arr[::8, ::8].mean(axis=(0, 1)).astype(np.float32) / 255.0
    wb_gain = np.clip(float(scene_mean.mean()) / np.maximum(0.12, scene_mean), 0.75, 1.35)
    crop = rgb_arr[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
    h, w = crop.shape[:2]
    if h < 8 or w < 8:
        c0 = np.clip((crop.mean(axis=(0, 1)) / 255.0) * wb_gain, 0.0, 1.0).astype(np.float32) if crop.size else np.zeros(3, np.float32)
        return c0, c0, c0
    wb_crop = np.clip((crop.astype(np.float32) / 255.0) * wb_gain, 0.0, 1.0)
    border = np.concatenate([wb_crop[0, :], wb_crop[-1, :], wb_crop[:, 0], wb_crop[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    x_lo, x_hi = (int(w * 0.34), max(int(w * 0.34) + 1, int(w * 0.66))) if is_tall else (int(w * 0.25), max(int(w * 0.25) + 1, int(w * 0.75)))
    upper = wb_crop[int(h * 0.20):max(int(h * 0.20) + 1, int(h * 0.50)), x_lo:x_hi].reshape(-1, 3)
    lower = wb_crop[int(h * 0.50):max(int(h * 0.50) + 1, int(h * 0.82)), x_lo:x_hi].reshape(-1, 3)
    def _clean_med(pts):
        if not len(pts):
            return bg.astype(np.float32)
        fg = pts[np.linalg.norm(pts - bg, axis=1) > 0.13]
        return np.median(fg if len(fg) >= max(4, int(0.15 * len(pts))) else pts, axis=0).astype(np.float32)
    up_c, lo_c = _clean_med(upper), _clean_med(lower)
    all_c = 0.60 * up_c + 0.40 * lo_c if is_tall else 0.55 * up_c + 0.45 * lo_c
    return all_c.astype(np.float32), up_c, lo_c


class SceneReporter:
    ORIENT_RU = {
        "STRAIGHT_UPRIGHT": "прямо на колёсах/дне",
        "YAW_90_UPRIGHT": "развернуть ПОПЕРЁК на 90° (не наклоняя)",
        "ON_SIDE_ROLL_90": "положить НА БОК (поворот 90°)",
        "ON_SIDE_ROLL_YAW_90": "положить на бок и развернуть поперёк",
        "TIPPED_PITCH_90": "поставить вертикально НА ТОРЕЦ",
        "TIPPED_PITCH_YAW_90": "поставить на торец и развернуть",
        "DIAGONAL_TILT_45": "наклонить ПО ДИАГОНАЛИ проёма (45°)",
        "L2_PIVOT_HOOK_AROUND_FRAME": "завести ЗАВОРОТОМ узлов вокруг косяка",
    }

    def __init__(self, core, lexicon):
        self.core = core
        self.lexicon = lexicon
        self._snapshots: Dict[int, dict] = {}
        self._next_snap_id: int = 1

    def get_world_snapshot(self, space_id: Optional[int] = None) -> dict:
        sp = space_id if space_id is not None else self.lexicon.space_id
        snap_tick = int(self.core.tick_counter)
        objs = {}
        for iid, inst in self.core.instances.items():
            if inst.space_id != sp or inst.vis_state == 3 or getattr(inst, "is_lod_part", False):
                continue
            rgb_list = [round(float(x), 3) for x in inst.props[:3]] if not np.any(np.isnan(inst.props[:3])) else None
            objs[iid] = {
                "name": self.lexicon.get_name(iid), "coords": inst.coords.round(3).tolist(),
                "vel": inst.velocity.round(3).tolist(), "size_m": (inst.half_extents * 2.0).round(2).tolist(),
                "mass": round(float(inst.mass), 2), "is_agent": bool(inst.is_agent),
                "vis_state": int(inst.vis_state), "state_code": int(inst.state_code),
                "rgb": rgb_list, "color": describe_rgb(inst.props[:3]),
            }
        snap_id = self._next_snap_id
        self._next_snap_id += 1
        snap = {"snapshot_id": snap_id, "tick": snap_tick, "space_id": sp,
                "focus_window": list(self.core.focus_window), "objects": objs}
        self._snapshots[snap_id] = snap
        if len(self._snapshots) > 32:
            del self._snapshots[min(self._snapshots.keys())]
        return snap

    def validate_async_proposal(self, snapshot_id: int, target_ids: list, ttl_ticks: int = 150,
                                max_drift_m: float = 1.8, current_space_id: Optional[int] = None) -> dict:
        snap = self._snapshots.get(snapshot_id)
        if snap is None:
            return {"valid": False, "reason": "SNAPSHOT_EXPIRED"}
        age_ticks = int(self.core.tick_counter) - snap["tick"]
        if age_ticks > ttl_ticks:
            return {"valid": False, "reason": f"TTL_EXCEEDED ({age_ticks} > {ttl_ticks} ticks)"}
        act_space = current_space_id if current_space_id is not None else self.lexicon.space_id
        if snap["space_id"] != act_space:
            return {"valid": False, "reason": f"SCENE_CHANGED ({snap['space_id']} -> {act_space})"}
        for tid in target_ids:
            inst = self.core.instances.get(tid)
            if inst is None or inst.vis_state == 3:
                return {"valid": False, "reason": f"TARGET_LOST (#{tid})"}
            if tid in snap["objects"]:
                drift = float(np.linalg.norm(inst.coords - np.asarray(snap["objects"][tid]["coords"], dtype=np.float32)))
                if drift > max_drift_m:
                    return {"valid": False, "reason": f"TARGET_DRIFTED (#{tid} moved {drift:.2f}m > {max_drift_m}m)"}
        return {"valid": True, "reason": "OK", "age_ticks": age_ticks}

    def get_limbic_report(self, limbic, self_id: int, forecast: Optional[dict] = None) -> dict:
        raw = limbic.evaluate_drives(tick=int(self.core.tick_counter), self_id=self_id, forecast=forecast)
        return {
            "state": raw["state"],
            "top_decision": (f"{raw['dominant'].polarity}: {raw['dominant'].drive} -> {raw['dominant'].reason}" if raw["dominant"] else "CALM"),
            "wants": [{"drive": w.drive, "strength": w.strength, "target": w.target_id, "cautious": w.cautious, "why": w.reason} for w in raw["wants"]],
            "dont_wants": [{"drive": d.drive, "strength": d.strength, "target": d.target_id, "why": d.reason} for d in raw["dont_wants"]],
        }

    def format_world_digest(self, brain, max_items: int = 25) -> str:
        total_counts, visible_lines, memory_lines = {}, [], []
        roster = getattr(brain, "episode_roster", {})
        all_ids = sorted(set(roster.keys()) | set(brain.core.instances.keys()))
        for iid in all_ids:
            if iid == brain.self_id:
                continue
            inst = brain.core.instances.get(iid)
            if inst is not None and (inst.parent_id not in (0, None) or getattr(inst, "is_lod_part", False)):
                continue
            rec = roster.get(iid)
            if inst is None and rec is None:
                continue
            raw_name = getattr(brain, 'observed_labels', {}).get(iid) or self.lexicon.get_name(iid)
            ru_cls = clean_concept_label(raw_name)
            total_counts[ru_cls] = total_counts.get(ru_cls, 0) + 1
            c = inst.coords if inst is not None else rec["coords"]
            cur_v = float(np.linalg.norm(inst.velocity)) if inst is not None else rec["cur_v"]
            max_v = max(cur_v, rec["max_v"] if rec else 0.0)
            bp_id = inst.blueprint_id if inst is not None else rec["bp_id"]
            st_code = inst.state_code if inst is not None else rec["state_code"]
            props = inst.props if (inst is not None and not np.isnan(inst.props[0])) else (rec["props"] if rec else np.full(8, np.nan))
            role_s = "живой агент" if (inst is not None and inst.is_agent) else "пассивный объект"
            kin = f"движется (пик {max_v:.1f} м/с)" if max_v >= 0.4 else "неподвижен"
            side = "слева" if c[0] < -0.5 else ("справа" if c[0] > 0.5 else "по центру")
            color = describe_rgb(props[:3])
            col_s = f", цвет: {color}" if color else ""
            bp = brain.core.blueprints.get(bp_id)
            phys_s = ""
            if bp is not None and hasattr(bp, "props"):
                parts = []
                if not np.isnan(bp.props[3]): parts.append(f"твёрдость={bp.props[3]:.2f}")
                if not np.isnan(bp.props[4]): parts.append(f"хрупкость={bp.props[4]:.2f}")
                if not np.isnan(bp.props[5]): parts.append(f"упругость={bp.props[5]:.2f}")
                if parts: phys_s = ", " + ", ".join(parts)
            l1_s = f" | L1: «{bp.l1_actions[st_code]['action']}»" if (bp and st_code in bp.l1_actions) else ""
            is_now_visible = (inst is not None and inst.vis_state != 3 and (brain.tick - (rec["last_seen_tick"] if rec else 0)) <= 10)
            entry = f"- {ru_cls} (#{iid}, {role_s}): {kin}, {side} (X={c[0]:.2f}м, Z={c[2]:.2f}м){col_s}{phys_s}{l1_s}"
            (visible_lines if is_now_visible else memory_lines).append(entry)

        ep_rels = brain.ctrl.social.get_confirmed_episode_relations(min_ticks=3)
        rel_lines = [
            (f"- Синхронное движение: #{r['a']} и #{r['b']}, {r['ticks']} кадров" if r["type"] == "MOVING_TOGETHER"
             else f"- Переноска/сопровождение: #{r['agent']} -> #{r['object']}, {r['ticks']} кадров")
            for r in ep_rels
        ]
        tr_lines = [
            f"- Тик {ev['tick']}: объект #{ev['object']} перешёл от #{ev['from_agent']} к #{ev['to_agent']} (интервал {ev['gap_ticks']} тик., разница цвета={ev['color_dist']})"
            for ev in getattr(brain.ctrl.social, "transfer_events", [])[-12:]
        ]
        att_lines = [
            f"- Зона #{z['id']} в точке {z['center']}м: {z['visits']} прилётов (объекты {z['obj_ids']})"
            for z in getattr(brain.ctrl.social, "attractor_zones", []) if z.get("visits", 0) >= 2
        ]
        sh_lines = [
            f"- Тик {sh['tick']}: одновременный разворот курса у {sh['count']} агентов ({sh['agent_ids']})"
            for sh in getattr(brain.ctrl.social, "collective_shifts", [])[-8:]
        ]
        lim = self.get_limbic_report(brain.ctrl.limbic, brain.self_id, brain.last_forecast)["state"]
        cnt_str = ", ".join(f"{k}: {v} шт." for k, v in total_counts.items()) or "нет"
        sections = [
            f"СВОДКА НАБЛЮДЕНИЙ ПРАВОГО ПОЛУШАРИЯ (участники: {cnt_str}).",
            f"\n1. СЕЙЧАС В КАДРЕ ({len(visible_lines)} шт.):", "\n".join(visible_lines[:max_items]) or "Нет активных объектов.",
            f"\n2. ПАМЯТЬ ЭПИЗОДА ({len(memory_lines)} шт.):", "\n".join(memory_lines[:max_items]) or "Нет.",
            "\n3. СВЯЗИ И ВЗАИМОДЕЙСТВИЯ:", "\n".join(rel_lines) or "Устойчивых связей пока не зафиксировано.",
        ]
        if tr_lines: sections.extend(["\n4. ПЕРЕХОДЫ ОБЪЕКТОВ МЕЖДУ АГЕНТАМИ (OBJECT_TRANSFER):", "\n".join(tr_lines)])
        if att_lines: sections.extend(["\n5. ТОЧКИ ПРИТЯЖЕНИЯ ТРАЕКТОРИЙ (TRAJECTORY_ATTRACTOR):", "\n".join(att_lines)])
        if sh_lines: sections.extend(["\n6. КОЛЛЕКТИВНЫЕ РАЗВОРОТЫ (COLLECTIVE_SHIFT):", "\n".join(sh_lines)])
        sections.append(f"\nЛИМБИКА НАБЛЮДАТЕЛЯ: энергия={lim['energy']} из 1.0, одиночество={lim['loneliness']}.")
        return "\n".join(sections)

    def build_scene_json_brief(self, brain) -> dict:
        agents, objects = [], []
        roster = getattr(brain, "episode_roster", {})
        all_ids = sorted(set(roster.keys()) | set(brain.core.instances.keys()))
        for iid in all_ids:
            if iid == brain.self_id:
                continue
            inst = brain.core.instances.get(iid)
            if inst is not None and (inst.parent_id not in (0, None) or getattr(inst, "is_lod_part", False)):
                continue
            rec = roster.get(iid)
            if inst is None and rec is None:
                continue
            props = inst.props if (inst is not None and not np.isnan(inst.props[0])) else (rec["props"] if rec else np.full(8, np.nan))
            bp_id = inst.blueprint_id if inst is not None else rec["bp_id"]
            bp = brain.core.blueprints.get(bp_id)
            item = {
                "id": int(iid), "bp_id": int(bp_id), "label": clean_concept_label(getattr(brain, "observed_labels", {}).get(iid) or self.lexicon.get_name(iid)),
                "color": describe_rgb(props[:3]),
                "max_v": round(float(rec["max_v"] if rec else (np.linalg.norm(inst.velocity) if inst else 0.0)), 1),
                "coords": (inst.coords if inst is not None else rec["coords"]).round(1).tolist(),
            }
            if not np.any(np.isnan(props[:3])):
                item["rgb"] = [round(float(x), 2) for x in props[:3]]
            if bp is not None and not np.isnan(bp.props[5]) and float(bp.props[5]) >= 0.2:
                item["restitution"] = round(float(bp.props[5]), 2)
            if inst is not None and inst.is_agent:
                prof = brain.ctrl.social.profiles.get(iid)
                if prof is not None and abs(float(prof.valence)) > 0.05:
                    item["valence"] = round(float(prof.valence), 2)
                agents.append(item)
            else:
                objects.append(item)
        agents.sort(key=lambda x: x.get("max_v", 0.0), reverse=True)
        objects.sort(key=lambda x: x.get("max_v", 0.0), reverse=True)
        rels = sorted(
            brain.ctrl.social.get_confirmed_episode_relations(min_ticks=3),
            key=lambda r: r.get("ticks", 0), reverse=True
        )[:10]
        t_graph = sorted(
            [{"from": k[0], "to": k[1], "count": v} for k, v in getattr(brain.ctrl.social, "transfer_graph", {}).items()],
            key=lambda x: x["count"], reverse=True
        )[:10]
        return {
            "tick": int(brain.tick), "space_id": int(brain.current_space_id),
            "active_agents": agents[:8], "passive_objects": objects[:5],
            "confirmed_relations": rels[:8],
            "object_transfers": list(getattr(brain.ctrl.social, "transfer_events", []))[-6:],
            "contact_clashes": list(getattr(brain.ctrl.social, "clash_events", []))[-4:],
            "attractor_zones": [z for z in getattr(brain.ctrl.social, "attractor_zones", []) if z.get("visits", 0) >= 2][:4],
            "collective_shifts": list(getattr(brain.ctrl.social, "collective_shifts", []))[-4:],
            "transfer_graph": t_graph[:8],
        }

    build_sports_json_brief = build_scene_json_brief

    @classmethod
    def _fmt_nested_items(cls, lst: list) -> str:
        return ", ".join(f"{n['name']}" + (f" [внутрь -> {cls._fmt_nested_items(n['nested_inside'])}]" if n.get("nested_inside") else "") for n in lst)

    @classmethod
    def format_spatial_brief(cls, title: str, res: dict) -> str:
        if "can_pass" in res:
            st = "ПРОЙДЁТ" if res["can_pass"] else "НЕ ПРОЙДЁТ (нужна разборка)"
            way = cls.ORIENT_RU.get(res.get("method", ""), res.get("method", ""))
            return f"[{title}] {st} ({way}, зазор {res.get('min_clearance_m', 0)*100:.0f} см)."
        if "vx" in res:
            return f"[{title}] Безопасная скорость толчка: ровно {res['vx']} м/с (остановится в X={res['predicted_x']} м)."
        if not res.get("fits_all"):
            return f"[{title}] НЕ ПОМЕСТЯТСЯ ({res.get('reason')})."
        lines = [f"[{title}] ВСЁ ПОМЕСТИТСЯ! Схема укладки:"]
        for it in res.get("layout", []):
            way = cls.ORIENT_RU.get(it.get("orientation", ""), it.get("orientation", ""))
            nest = f" -> ВНУТРЬ вложить: {cls._fmt_nested_items(it['nested_inside'])}" if it.get("nested_inside") else ""
            lines.append(f"  • {it['name']}: {way} (в точку {it['min_xyz']} м){nest}")
        return "\n".join(lines)


class EpisodeNarrator:
    def __init__(self, bridge, sim_tau: float = 0.86, max_merge_speed_mps: float = 8.5):
        self.bridge = bridge
        self.sim_tau = sim_tau
        self.max_merge_speed_mps = float(max_merge_speed_mps)
        self.entities, self.track_to_canon, self.key_events = {}, {}, []
        self._fast_logged, self._rel_logged, self._tr_logged, self._next_cid = set(), set(), set(), 1

    def ingest_pulse(self, tid: int, ru_cls: str, essence: np.ndarray, coords: np.ndarray,
                     clean_vel: np.ndarray, rgb: np.ndarray, t_sec: float):
        e_norm = essence / (float(np.linalg.norm(essence)) + 1e-6)
        cid = self.track_to_canon.get(tid)
        if cid is None:
            best_c, best_s = None, self.sim_tau
            for cand_id, ent in self.entities.items():
                dt_gap = t_sec - ent["last_t"]
                if ent["cls"] == ru_cls and 0.0 < dt_gap <= 6.0:
                    if float(np.linalg.norm(coords[:2] - ent["last_coords"][:2])) > (1.5 + self.max_merge_speed_mps * dt_gap):
                        continue
                    sim = float(np.dot(e_norm, ent["essence"]))
                    if sim > best_s:
                        best_s, best_c = sim, cand_id
            if best_c is not None:
                cid = best_c
            else:
                cid = self._next_cid
                self._next_cid += 1
                side = "слева" if coords[0] < -0.5 else ("справа" if coords[0] > 0.5 else "по центру")
                self.entities[cid] = {
                    "cls": ru_cls, "color": describe_rgb(rgb), "essence": e_norm.copy(),
                    "max_v": 0.0, "first_t": t_sec, "last_t": t_sec, "side": side,
                    "z0": float(coords[2]), "last_coords": coords.copy(),
                }
            self.track_to_canon[tid] = cid
        ent = self.entities[cid]
        ent["last_t"], ent["last_coords"] = t_sec, coords.copy()
        ent["essence"] = 0.8 * ent["essence"] + 0.2 * e_norm
        ent["essence"] /= (float(np.linalg.norm(ent["essence"])) + 1e-6)
        spd = float(np.linalg.norm(clean_vel))
        ent["max_v"] = max(ent["max_v"], spd)
        if spd >= 2.5 and cid not in self._fast_logged:
            self._fast_logged.add(cid)
            self.key_events.append(f"• {t_sec:04.1f}с: {ru_cls} #{cid} ({ent['color']}) ускорился до {spd:.1f} м/с.")

    def ingest_relations(self, brain, t_sec: float):
        for r in brain.ctrl.social.get_confirmed_episode_relations(min_ticks=3):
            rk = (r["type"], r.get("a", r.get("agent")), r.get("b", r.get("object")))
            if rk not in self._rel_logged:
                self._rel_logged.add(rk)
                if r["type"] == "MOVING_TOGETHER":
                    self.key_events.append(f"• {t_sec:04.1f}с: #{r['a']} и #{r['b']} двигались синхронно.")
                elif r["type"] == "CARRYING":
                    self.key_events.append(f"• {t_sec:04.1f}с: #{r['agent']} сопровождает/несёт #{r['object']}.")
        for ev in getattr(brain.ctrl.social, "transfer_events", []):
            pk = (ev["tick"], ev["from_agent"], ev["to_agent"], ev["object"])
            if pk not in self._tr_logged:
                self._tr_logged.add(pk)
                self.key_events.append(f"• {t_sec:04.1f}с: переход объекта #{ev['object']} от #{ev['from_agent']} к #{ev['to_agent']}.")

    def build_compact_report(self, duration_sec: float, cam_speed: float, learned_classes: dict) -> str:
        by_cls, details = {}, []
        for cid, e in self.entities.items():
            by_cls[e["cls"]] = by_cls.get(e["cls"], 0) + 1
            st = "неподвижен" if e["max_v"] < 0.5 else f"двигался (до {e['max_v']:.1f} м/с)"
            details.append(f"  - {e['cls']} #{cid}: цвет {e['color']}, {e['side']} (~{e['z0']:.1f}м), {st} [{e['first_t']:.1f}с..{e['last_t']:.1f}с]")
        comp = ", ".join(f"{k}: {v}" for k, v in by_cls.items()) or "пусто"
        l1_lines = [f"  - {k} [{v.get('origin', 'ПАМЯТЬ')} | Ступень {v.get('stage', 1)} ({v.get('obs', 1)} встреч) | V_пик={v.get('max_v', 0.0):.1f}м/с] -> L1: «{v.get('l1_action')}»"
                    for k, v in learned_classes.items()]
        return "\n".join([
            f"[СВОДКА СЦЕНЫ | 00:00–{duration_sec:04.1f}с | шаг наблюдателя {cam_speed:.1f} м/с]",
            f"1. СОСТАВ: {comp}.", "\n".join(details),
            "\n2. КЛЮЧЕВЫЕ СОБЫТИЯ:", "\n".join(self.key_events) or "  • Спокойная обстановка без резких событий.",
            "\n3. ВЫУЧЕННЫЕ СВОЙСТВА L1:", "\n".join(l1_lines) or "  • Нет новых классов.",
        ])
