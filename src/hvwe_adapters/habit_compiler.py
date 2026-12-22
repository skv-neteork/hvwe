from typing import Dict, List, Optional
import numpy as np

AXIS_MAP = {
    "r": 0, "g": 1, "b": 2,
    "hardness": 3, "fragility": 4, "restitution": 5, "thermal": 6, "solidity": 7,
    "speed": 8,
}

class HabitCompiler:
    """
    Раскладывает ответ LLM строго на 2 этажа без хранения лишних текстов:
    - Уровень 1 (Основа, активна всегда): габариты коробки, масса, базовые props и дефолтный рефлекс.
    - Уровень 2 (Структура, спит до контакта): 3D-узлы part_schema (offset, half_extents, dof) и якоря state_anchors.
    """
    @staticmethod
    def build_llm_prompt(concept_label: str) -> str:
        return (
            f"Return STRICT JSON physical spec for '{concept_label}' split into L1 (basics) and L2 (3D parts & states): "
            '{"l1_basics": {"mass": kg, "half_extents": [x,y,z], "default_action": "CMD", '
            '"props": {"hardness":0..1, "fragility":0..1, "thermal":-1..1}}, '
            '"l2_structure": {"parts": [{"role":"name", "offset":[dx,dy,dz], "half_extents":[hx,hy,hz], "dof":"rotate|slide|fixed"}], '
            '"states": [{"when":{"r":0..1,"g":0..1,"b":0..1}, "action":"CMD", "urgent":bool}]}}'
        )

    @staticmethod
    def compile_patch(brain, bp_id: int, base_props: Optional[Dict[str, float]] = None,
                      states: Optional[List[dict]] = None, l1_basics: Optional[dict] = None,
                      l2_structure: Optional[dict] = None, from_book: bool = True) -> dict:
        bp = brain.core.blueprints.get(bp_id)
        if bp is None:
            return {"l1_set": False, "l2_parts": 0, "l2_states": 0}

        # --- УРОВЕНЬ 1: Быстрая основа (коробка, масса, props, базовое действие) ---
        basics = l1_basics or {}
        if "mass" in basics:
            bp.mass_default = max(0.01, float(basics["mass"]))
        for _k, _a in (("static_prob", "static_prob"), ("typical_speed", "typical_speed"), ("danger", "danger")):
            if basics.get(_k) is not None:
                setattr(bp, _a, float(basics[_k]) if _k != "static_prob" else min(1.0, max(0.0, float(basics[_k]))))
        merged_props = dict(base_props or {})
        merged_props.update(basics.get("props", {}))
        for k, v in merged_props.items():
            ax = AXIS_MAP.get(k.lower())
            if ax is not None and ax < 8:
                bp.props[ax] = float(v)

        if "default_action" in basics:
            brain.loop.laws.distill_l1_l2(bp, state_code=1, quick_action=str(basics["default_action"]), from_book=from_book)

        # --- УРОВЕНЬ 2: Спящая 3D-структура частей (раскрывается только через expand_lod вблизи!) ---
        struct = l2_structure or {}
        raw_parts = struct.get("parts", [])
        clean_parts = []
        for pt in raw_parts:
            if isinstance(pt, str):
                role_s = pt.strip()
                if not role_s:
                    continue
                clean_parts.append({
                    "role": role_s,
                    "offset": (0.0, 0.0, 0.0),
                    "half_extents": (0.03, 0.03, 0.03),
                    "mass_ratio": 1.0 / max(1, len(raw_parts)),
                    "dof": "fixed",
                })
                continue
            if not isinstance(pt, dict):
                continue
            off_raw = pt.get("offset", (0.0, 0.0, 0.0))
            he_raw = pt.get("half_extents", (0.03, 0.03, 0.03))
            off_t = tuple(float(x) for x in (off_raw if isinstance(off_raw, (list, tuple)) and len(off_raw) >= 3 else (0.0, 0.0, 0.0))[:3])
            he_t = tuple(float(x) for x in (he_raw if isinstance(he_raw, (list, tuple)) and len(he_raw) >= 3 else (0.03, 0.03, 0.03))[:3])
            clean_parts.append({
                "role": str(pt.get("role", "part")),
                "offset": off_t,
                "half_extents": he_t,
                "mass_ratio": float(pt.get("mass_ratio", 1.0 / max(1, len(raw_parts)))),
                "dof": str(pt.get("dof", "fixed")),
            })
        if clean_parts:
            bp.part_schema = clean_parts

        all_states = list(states or []) + list(struct.get("states", []))
        compiled_st = 0
        for idx, st in enumerate(all_states, start=10):
            if not isinstance(st, dict) or not isinstance(st.get("when"), dict) or "action" not in st:
                continue
            num_feats = {}
            for k, v in st.get("when", {}).items():
                if isinstance(k, str) and k.lower() in AXIS_MAP:
                    try:
                        num_feats[AXIS_MAP[k.lower()]] = float(v)
                    except (TypeError, ValueError):
                        pass
            if not num_feats:
                continue
            brain.core.register_state_habit(
                bp_id=bp_id, state_code=int(st.get("state_code", idx)), target_features=num_feats,
                action=str(st["action"]), radius=float(st.get("radius", 0.38)),
                urgent=bool(st.get("urgent", False)), from_book=from_book,
            )
            compiled_st += 1

        return {"l1_set": True, "l2_parts": len(bp.part_schema), "l2_states": compiled_st}
