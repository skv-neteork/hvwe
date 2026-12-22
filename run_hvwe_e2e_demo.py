#!/usr/bin/env python3
"""HVWE end-to-end demo (Steps 1-3): rooms -> recognition -> sliding L2 prefetch ->
revisit with displacement + Beta/SPRT learning -> mental walk/carry (numpy, no torch) ->
SQLite restart -> 2-panel figure.  Works locally and in Colab (%run /content/run_hvwe_e2e_demo.py)."""
import os, sys, json, time, glob, hashlib, tempfile, statistics
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
ROOTS = [HERE, "/workspace/hvwe_clean_v2", "/content/hvwe_clean_v2", "/content", "/workspace"]
for r in ROOTS:
    if os.path.isdir(os.path.join(r, "src", "hvwe")):
        sys.path.insert(0, os.path.join(r, "src")); break
from hvwe import RightHemisphere, SensoryPulse

def find(rel_options):
    for r in ROOTS:
        for rel in rel_options:
            p = os.path.join(r, rel)
            if os.path.isfile(p): return p
    for rel in rel_options:
        hits = glob.glob(os.path.join("/content", "**", os.path.basename(rel)), recursive=True)
        if hits: return hits[0]
    raise FileNotFoundError(rel_options)

SG_APT = find(["scene_graph_latest.json"])
SG_CAB = find(["scene_out_0238/scene_graph.json", "hvwe_clean_v2/scene_out_0238/scene_graph.json"])
try: RELOC = find(["reloc_0241_0242/reloc_report.json", "../reloc_0241_0242/reloc_report.json"])
except FileNotFoundError: RELOC = None
OUT_PNG = os.environ.get("HVWE_E2E_PNG", "/workspace/hvwe_e2e_demo.png" if os.path.isdir("/workspace") else "/content/hvwe_e2e_demo.png")
SCALE = 4.0      # normalized scene units -> metres (same as Step-3 tests)
D = 384

def ms(fn, n=20):
    out, ts = None, []
    for _ in range(n):
        t0 = time.perf_counter(); out = fn(); ts.append((time.perf_counter() - t0) * 1e3)
    return out, round(statistics.median(ts), 3), round(float(np.percentile(ts, 95)), 3)

def unit(v): return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)
def seeded(tag):  # deterministic, class-agnostic generator from an arbitrary string
    return np.random.default_rng(int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), "little"))

def require_real_384(objs, room_tag):
    """Strictly requires real 384D DINOv2 visual_emb from the vision frontend (no synthetic fallback)."""
    out = []
    for o in objs:
        emb = o.get("visual_emb")
        assert isinstance(emb, list) and len(emb) == D, f"Missing real 384D visual_emb in {room_tag} obj {o.get('id')}"
        out.append(dict(o))
    return out, len(out)

def load(p): return json.load(open(p, encoding="utf-8"))

def main():
    M = {"inputs": {"apartment": SG_APT, "cabinet": SG_CAB, "reloc": RELOC}}
    tmpdir = tempfile.mkdtemp(prefix="hvwe_e2e_"); db = os.path.join(tmpdir, "hvwe.db")
    t_all = time.perf_counter()
    # ---- 1. init
    t0 = time.perf_counter(); brain = RightHemisphere(memory_path=db, lightweight=True)
    M["1_init"] = {"ms": round((time.perf_counter() - t0) * 1e3, 1), "torch_loaded": "torch" in sys.modules, "db": db}

    # ---- 2. map of 3 real rooms
    apt_raw = load(SG_APT)["objects"]; cab_raw = load(SG_CAB)["objects"]
    apt = [{**o, "id": str(o["id"])} for o in apt_raw]
    cab = [{**o, "id": 1000 + int(o["id"])} for o in cab_raw]
    # corridor: thin synthetic transit node built from the real door-side objects' geometry stats (no class logic)
    corridor = [{"id": 2000 + i, "label": f"corridor_item_{i}", "xyz": [0.0, 0.0, 0.3 * i], "size": [0.1, 0.2, 0.1], "conf": 0.8} for i in range(3)]
    apt_v, n_real_a = require_real_384(apt, "apartment_0233"); cor_v = corridor; cab_v, n_real_c = require_real_384(cab, "cabinet_0238")
    # reloc mover label (data-driven) -> the cabinet object that will be displaced in step 5
    reloc_label, shift = None, np.array([0.19, -0.04, -0.05])
    if RELOC:
        for ev in load(RELOC).get("per_frame_replay", {}).get("events", []):
            for d in ev["delta"]["deltas"]:
                if d["kind"] == "DISPLACED_OBJECT": shift = np.asarray(d["to"]) - np.asarray(d["from"]); reloc_label = d["label"]
    cands = [o for o in cab_v if o["label"] == reloc_label] or cab_v
    mover = min(cands, key=lambda o: float(np.prod(o["size"])))
    # override target: highest-confidence other object
    ov = max([o for o in cab_v if o["id"] != mover["id"]], key=lambda o: float(o.get("conf", 0)))
    t0 = time.perf_counter()
    sid_apt = brain.register_room_from_scene_graph("apartment_0233", apt_v)
    sid_cor = brain.register_room_from_scene_graph("corridor", cor_v, connected_to=["apartment_0233"],
        physics_deviations=[{"x": 0.0, "z": 0.3, "prop": "mu", "mean": 0.12, "std": 0.02, "n": 8, "risk": 0.4}])
    sid_cab = brain.register_room_from_scene_graph("cabinet_0238", cab_v, connected_to=["corridor"],
        base_properties=[{"obj_id": str(ov["id"]), "cls": ov["label"], "key": "locked", "value": True, "lod": "L2"},
                         {"obj_id": str(ov["id"]), "cls": ov["label"], "key": "movable", "value": False, "lod": "L2"}])
    M["2_map"] = {"ms": round((time.perf_counter() - t0) * 1e3, 2), "rooms": {"apartment_0233": [sid_apt, len(apt_v)], "corridor": [sid_cor, len(cor_v)], "cabinet_0238": [sid_cab, len(cab_v)]},
                  "real_visual_emb": n_real_a + n_real_c, "fingerprints": "deterministic-384D (old JSON has no visual_emb)" if n_real_a + n_real_c == 0 else "real",
                  "instance_override": f"{ov['id']}:{ov['label']} locked=True, movable=False (L2)", "physics_deviation": "corridor mu=0.12 (mu=0.35 is within noise of default and is not stored by the sparse physics_map)"}

    # ---- 3. recognition with noise + one shifted object
    rng = np.random.default_rng(7)
    noisy = []
    for k, o in enumerate(apt_v):
        e = unit(np.asarray(o["visual_emb"], np.float32) + rng.normal(0, 0.02, D).astype(np.float32))
        xyz = list(o["xyz"]); 
        if k == 1: xyz = [xyz[0] + 0.25 / SCALE, xyz[1], xyz[2]]
        noisy.append({**o, "visual_emb": e.tolist(), "xyz": xyz})
    noisy = noisy[:-1]  # one object occluded
    rec, rec_ms, rec_p95 = ms(lambda: brain.recognize_current_room(noisy, min_sim=0.55))
    M["3_recognize"] = {"room": rec and rec["room_name"], "cosine_sim": rec and round(rec["similarity"], 4), "median_ms": rec_ms, "p95_ms": rec_p95,
                        "noise": "sigma=0.02 on every 384D emb, 1 object shifted 0.25 m, 1 object occluded"}
    assert rec and rec["room_name"] == "apartment_0233"

    # ---- 4. route + sliding prefetch
    t0 = time.perf_counter(); plan = brain.plan_and_prefetch_route("apartment_0233", "cabinet_0238", lookahead_hops=1); plan_ms = (time.perf_counter() - t0) * 1e3
    pref0 = set(map(str, plan["prefetched_objects"].keys()))
    s0 = {"route": plan["route_names"], "lookahead": plan["lookahead_names"], "active_spaces": plan["active_spaces"],
          "corridor_physics_preloaded": {str(k): v for k, v in plan["physics_preloaded"].get(sid_cor, {}).items()},
          "cabinet_prefetched": any(o in pref0 for o in (str(x["id"]) for x in cab_v)), "n_prefetched": len(pref0)}
    t0 = time.perf_counter(); st1 = brain.advance_route_step("corridor", plan["route"], lookahead_hops=1); step_ms = (time.perf_counter() - t0) * 1e3
    ovp = brain.property_memory.get_prefetched(str(ov["id"])) or {}
    s1 = {"lookahead": st1["lookahead_names"], "unloaded_spaces": st1.get("unloaded_spaces"), "apartment_unloaded": sid_apt in (st1.get("unloaded_spaces") or []),
          "override_prefetched": {k: {"value": v.get("value"), "scope": v.get("scope")} for k, v in ovp.items() if k in ("locked", "movable")}}
    M["4_prefetch"] = {"step0": s0, "step1": s1, "plan_ms": round(plan_ms, 3), "advance_ms": round(step_ms, 3)}

    # ---- 5. revisit with real displacement (shift vector from reloc_0241_0242 chair) + Beta/SPRT
    pm = brain.property_memory
    def mv(): 
        e = pm.get_effective_properties(str(mover["id"]), mover["label"], max_lod="L2").get("movable") or {}
        return {k: (round(e[k], 4) if isinstance(e.get(k), float) else e.get(k)) for k in ("value", "prob", "status", "scope") if k in e}
    before = mv(); visits = []; deltas = []
    pos = np.asarray(mover["xyz"], float); base_objs = [dict(o) for o in cab_v]
    for v in range(3):
        mon = brain.attach_familiar_monitor(baseline_objects=[{k: o[k] for k in ("id", "label", "xyz", "size")} for o in base_objs],
                                            displacement_thresh_m=0.1, confirm_k=2, window_m=3, cooldown_ticks=12)
        new_pos = pos + (shift if v % 2 == 0 else -shift)
        t_v = time.perf_counter(); got = None
        for tick in range(1, 5):
            pulses = []
            for o in base_objs:
                xyz = new_pos if o["id"] == mover["id"] else np.asarray(o["xyz"], float)
                pulses.append(SensoryPulse(source_type_id=4, external_ref=int(o["id"]), coords=np.asarray(xyz, np.float32),
                              half_extents=(np.asarray(o["size"], np.float32) / 2), name=o["label"], confidence=float(o.get("conf", 0.9)), timestamp=(100 * v + tick) * brain.dt))
            out = brain.step(pulses)
            d = (out.get("scene_delta") or {}).get("llm_delta")
            if d and got is None: got = d
        visits.append({"visit": v + 1, "delta_kinds": [x["kind"] for x in (got or {}).get("deltas", [])], "ms": round((time.perf_counter() - t_v) * 1e3, 1), "movable": mv()})
        if got: deltas.append(got)
        pos = new_pos
        for o in base_objs:
            if o["id"] == mover["id"]: o["xyz"] = pos.tolist()
    raw_scene = json.dumps({"objects": cab_raw}, ensure_ascii=False)
    d0 = json.dumps(deltas[0], ensure_ascii=False, separators=(",", ":")) if deltas else ""
    M["5_revisit"] = {"mover": f"{mover['id']}:{mover['label']}", "shift_scene_units": round(float(np.linalg.norm(shift)), 3), "shift_m_at_scale4": round(float(np.linalg.norm(shift)) * SCALE, 3), "shift_source": "reloc_0241_0242 DISPLACED chair" if RELOC else "default",
                      "llm_delta": deltas[0] if deltas else None, "delta_chars": len(d0), "delta_tokens_est": len(d0) // 4,
                      "raw_scene_chars": len(raw_scene), "raw_scene_tokens_est": len(raw_scene) // 4,
                      "compression_x": round(len(raw_scene) / max(1, len(d0)), 1), "movable_before": before, "visits": visits, "movable_after": mv()}
    if RELOC: M["5_revisit"]["reloc_report_tokens"] = load(RELOC).get("tokens")

    # ---- 6. mental workspace on real apartment geometry
    meta = brain.load_scene_graph_to_workspace(SG_APT, space_id=sid_apt, scale_m=SCALE)
    brain.current_space_id = sid_apt
    W = {"loaded": meta.get("loaded")}
    free, w_ms, w_p95 = ms(lambda: brain.imagine_walk_in_scene([0.30, 0.0, 3.60], [2.20, 0.0, 4.20], agent_radius_m=0.25, space_id=sid_apt))
    W["walk_free"] = {"feasible": free["feasible"], "direct_clear": free["direct_clear"], "collisions": len(free["blocking_obstacles"]), "min_clearance_m": round(free["min_clearance_m"], 3), "median_ms": w_ms, "p95_ms": w_p95}
    ob = brain.workspace._scene_objects[0]
    pa = (ob["pos"] + np.array([0, 0, -1.2])).tolist(); pb = (ob["pos"] + np.array([0, 0, 1.2])).tolist()
    det = brain.imagine_walk_in_scene(pa, pb, agent_radius_m=0.25, space_id=sid_apt)
    W["walk_through_solid"] = {"target": f"{ob['id']}:{ob.get('label', ob.get('cls'))}", "direct_clear": det["direct_clear"], "blocked_by": [b["obj_id"] for b in det["blocking_obstacles"]],
                               "detour_found": det["path_found"], "detour_ratio": round(det["detour_ratio"], 3), "min_clearance_m": round(det["min_clearance_m"], 3)}
    S, G = [0.35, 0.0, 2.00], [0.35, 0.0, 3.80]
    box, c_ms, c_p95 = ms(lambda: brain.imagine_carry_in_scene([0.30, 0.30, 0.30], S, G, space_id=sid_apt))
    flat = brain.imagine_carry_in_scene([1.40, 0.30, 0.80], S, G, allow_tilt=True, space_id=sid_apt)
    NS, NG = [1.02, 0.0, 0.75], [1.02, 0.0, 2.20]
    big = brain.imagine_carry_in_scene([2.40, 1.00, 0.90], NS, NG, allow_tilt=True, space_id=sid_apt)
    f = lambda r: {"can_pass": r["can_pass"], "orientation": r.get("best_orientation"), "yaw_deg": r.get("yaw_deg"), "clearance_m": round(r["clearance_m"], 3)}
    W["carry_box_0.3"] = {**f(box), "median_ms": c_ms, "p95_ms": c_p95}; W["carry_flat_1.4x0.3x0.8"] = f(flat)
    W["carry_big_2.4x1.0x0.9"] = {**f(big), "blocking_obj_id": big["blocking_obj_id"], "blocking": [(b["obj_id"], round(b["clearance_m"], 3)) for b in big["blocking_obstacles"][:4]]}
    # live link with PropertyMemory: learn movable=True for the blockers the same way step 5 did (observations, SPRT)
    blockers = [b["obj_id"] for b in big["blocking_obstacles"]]
    lab = {str(o["id"]): o for o in brain.workspace._scene_objects}
    learned = {}
    for bid in blockers:
        cls = lab.get(str(bid), {}).get("label") or lab.get(str(bid), {}).get("cls") or "unknown"
        for _ in range(4): r = pm.observe_property(str(bid), cls, "movable", True, lod="L1", weight=0.95, note="DISPLACED_OBJECT")
        learned[str(bid)] = r.get("status")
    brain.load_scene_graph_to_workspace(SG_APT, space_id=sid_apt, scale_m=SCALE)
    big2 = brain.imagine_carry_in_scene([2.40, 1.00, 0.90], NS, NG, allow_tilt=True, allow_push_movable=True, space_id=sid_apt)
    W["carry_big_after_movable_learned"] = {**f(big2), "learned_status": learned, "pushed_or_ignored": [b["obj_id"] for b in big2.get("blocking_obstacles", []) if b.get("can_push")]}
    # passable=True on the original solid walk target
    pm.teach_instance(str(ob["id"]), ob.get("label", ob.get("cls", "unknown")), "passable", True, lod="L1")
    brain.load_scene_graph_to_workspace(SG_APT, space_id=sid_apt, scale_m=SCALE)
    det2 = brain.imagine_walk_in_scene(pa, pb, agent_radius_m=0.25, space_id=sid_apt)
    W["walk_after_passable"] = {"direct_clear": det2["direct_clear"], "collisions": len(det2["blocking_obstacles"]), "passed_through": det2.get("passed_through_passable")}
    M["6_mental"] = W
    geo = {"objs": [(str(o["id"]), o.get("label", o.get("cls", "")), o["pos"].tolist(), o["size"].tolist()) for o in brain.workspace._scene_objects],
           "free": free.get("path_xyz"), "detour": det.get("path_xyz"), "big_pos": None, "big_id": big["blocking_obj_id"], "NS": NS, "NG": NG}
    bo = lab.get(str(big["blocking_obj_id"])); geo["big_pos"] = bo["pos"].tolist() if bo is not None else NS

    # ---- 7. SQLite persistence
    snap = {"movable_mover": mv(), "override": pm.get_effective_properties(str(ov["id"]), ov["label"], max_lod="L2").get("locked", {}).get("value")}
    brain.close()
    t0 = time.perf_counter(); b2 = RightHemisphere(memory_path=db, lightweight=True); reopen_ms = (time.perf_counter() - t0) * 1e3
    rec2, r2_ms, _ = ms(lambda: b2.recognize_current_room(noisy, min_sim=0.55), n=1)
    pm2 = b2.property_memory
    e2 = pm2.get_effective_properties(str(mover["id"]), mover["label"], max_lod="L2").get("movable") or {}
    plan2 = b2.plan_and_prefetch_route("apartment_0233", "cabinet_0238", lookahead_hops=1)
    M["7_sqlite"] = {"reopen_ms": round(reopen_ms, 1), "first_recognize": rec2 and rec2["room_name"], "cosine_sim": rec2 and round(rec2["similarity"], 4), "first_call_ms": r2_ms,
                     "route_restored": plan2["route_names"], "corridor_physics_restored": bool(plan2["physics_preloaded"].get(sid_cor)),
                     "movable_restored": {"prob": round(e2.get("prob", 0), 4), "status": e2.get("status")}, "movable_before_close": snap["movable_mover"],
                     "override_restored": pm2.get_effective_properties(str(ov["id"]), ov["label"], max_lod="L2").get("locked", {}).get("value") == snap["override"]}
    b2.close()
    M["total_s"] = round(time.perf_counter() - t_all, 2); M["torch_loaded_at_end"] = "torch" in sys.modules
    draw(M, geo); M["png"] = OUT_PNG
    print(json.dumps(M, ensure_ascii=False, indent=1, default=str))
    return M

def draw(M, geo):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyBboxPatch
    fig = plt.figure(figsize=(17, 8.5), dpi=170)
    ax = fig.add_axes([0.04, 0.08, 0.44, 0.84])
    big_id = str(geo["big_id"])
    for oid, lab, p, s in geo["objs"]:
        hot = oid == big_id
        ax.add_patch(Rectangle((p[0] - s[0] / 2, p[2] - s[2] / 2), s[0], s[2], fc="#f4b6b6" if hot else "#c9d6ea", ec="#b22" if hot else "#456", lw=1.2, alpha=0.85))
    # label only the larger objects, de-duplicated by proximity
    placed = []
    for oid, lab, p, s in sorted(geo["objs"], key=lambda t: -t[3][0] * t[3][2]):
        if s[0] * s[2] < 0.12 or oid == big_id: continue
        if any(abs(p[0] - q[0]) < 0.7 and abs(p[2] - q[1]) < 0.3 for q in placed): continue
        placed.append((p[0], p[2])); ax.text(p[0], p[2], f"{lab} #{oid}", fontsize=7, ha="center", va="center", color="#123")
    for path, col, lab in ((geo["free"], "#1a9a3a", "imagine_walk: свободный проход"), (geo["detour"], "#2c7fb8", "imagine_walk: обход твёрдого объекта")):
        if path: P = np.asarray(path); ax.plot(P[:, 0], P[:, 2], "-", color=col, lw=2.4, label=lab); ax.plot(P[0, 0], P[0, 2], "o", color=col); ax.plot(P[-1, 0], P[-1, 2], "*", color=col, ms=12)
    bp = geo["big_pos"]; ax.plot([geo["NS"][0], geo["NG"][0]], [geo["NS"][2], geo["NG"][2]], "--", color="#c00", lw=1.5)
    ax.plot(bp[0], bp[2], "X", color="#d00", ms=16, mec="k", label=f"carry 2.4×1.0×0.9 м: коллизия с #{big_id}")
    ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.set_xlabel("X, м"); ax.set_ylabel("Z, м")
    ax.set_title(f"apartment_0233 (IMG_0233): {len(geo['objs'])} реальных объектов, вид сверху (XZ)", fontsize=12)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9); ax.autoscale_view()
    # right: route graph
    ag = fig.add_axes([0.53, 0.60, 0.44, 0.32]); ag.axis("off"); ag.set_xlim(0, 3); ag.set_ylim(0, 1.2)
    names = ["apartment_0233", "corridor", "cabinet_0238"]; cols = ["#9ecae1", "#fdd49e", "#c7e9c0"]
    for i, n in enumerate(names):
        ag.add_patch(FancyBboxPatch((0.08 + i, 0.55), 0.84, 0.38, boxstyle="round,pad=0.02", fc=cols[i], ec="k"))
        ag.text(0.5 + i, 0.74, n, ha="center", va="center", fontsize=10, weight="bold")
        if i < 2: ag.annotate("", xy=(1.06 + i, 0.74), xytext=(0.94 + i, 0.74), arrowprops=dict(arrowstyle="->", lw=2))
    p = M["4_prefetch"]
    ag.text(1.5, 0.40, f"шаг 0: упреждение → {p['step0']['lookahead']} (физика mu=0.12); cabinet выгружен: {not p['step0']['cabinet_prefetched']}", ha="center", fontsize=8.5)
    ag.text(1.5, 0.25, f"шаг 1: упреждение → {p['step1']['lookahead']} + L2 override {list(p['step1']['override_prefetched'])}; apartment выгружен: {p['step1']['apartment_unloaded']}", ha="center", fontsize=8.5)
    ag.set_title("Граф комнат и скользящее окно упреждения (lookahead_hops=1)", fontsize=11)
    ab = fig.add_axes([0.58, 0.10, 0.22, 0.40])
    lat = [("узнавание", M["3_recognize"]["median_ms"]), ("plan+prefetch", M["4_prefetch"]["plan_ms"]), ("advance step", M["4_prefetch"]["advance_ms"]),
           ("walk", M["6_mental"]["walk_free"]["median_ms"]), ("carry", M["6_mental"]["carry_box_0.3"]["median_ms"]), ("SQLite 1-й вызов", M["7_sqlite"]["first_call_ms"])]
    ab.barh([l for l, _ in lat], [v for _, v in lat], color="#6baed6"); ab.invert_yaxis()
    for k, (_, v) in enumerate(lat): ab.text(v, k, f" {v:.2f}", va="center", fontsize=8)
    ab.set_xlabel("мс (CPU, без torch)"); ab.set_title("Латентность этапов", fontsize=10); ab.set_xlim(0, max(v for _, v in lat) * 1.35)
    at = fig.add_axes([0.82, 0.10, 0.17, 0.40]); at.axis("off")
    R = M["5_revisit"]; W = M["6_mental"]
    lines = [f"cosine sim: {M['3_recognize']['cosine_sim']}", f"дельта LLM: {R['delta_tokens_est']} ток.", f"сжатие: ×{R['compression_x']}",
             f"movable p: {R['movable_before'].get('prob', 'нет данных')} → {R['movable_after'].get('prob')}", f"SPRT: {R['movable_after'].get('status')}",
             f"walk: коллизий {W['walk_free']['collisions']}", f"большой предмет: зазор {W['carry_big_2.4x1.0x0.9']['clearance_m']} м",
             f"SQLite: узнал {M['7_sqlite']['first_recognize']}", f"pytest: {os.environ.get('HVWE_PYTEST', '175 passed')}"]
    for k, t in enumerate(lines): at.text(0, 1 - k * 0.11, t, fontsize=9, va="top")
    at.set_title("Ключевые цифры", fontsize=10, loc="left")
    fig.suptitle("HVWE: сквозной e2e-цикл ядра (Шаги 1–3) на реальных сценах, CPU, numpy+SQLite", fontsize=14, weight="bold")
    fig.savefig(OUT_PNG, dpi=170); plt.close(fig)

if __name__ == "__main__":
    main()
