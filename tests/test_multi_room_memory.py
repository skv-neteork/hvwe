"""Unit & integration tests for HVWE Multi-Room Memory v1 contract.

Covers all 7 edge cases:
1. Canonical trajectory parser (2 / 3 / 5 columns) & SE(2)+dy alignment consistency.
2. Saddle-Pinch anti-fragmentation (L-shaped room stays 1 room; doorway-pinched pair splits into 2).
3. Persistent room_id invariance under yaw rotation (-54.5 deg) & area-rank swap across visits.
4. Partial visit (only 1 room filmed out of 2) preserves unvisited room & landmarks without false MISSING.
5. Wall-spike noise resistance (majority-vote occupancy + anti-split guard).
6. Cross-room MOVED_LANDMARK (from_room_id / to_room_id) & object against shared wall side snapping.
7. Real v19/v15 integration regression (sc_k1 + sc_k2 + sc_long1 when artifacts exist on disk).
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from typing import Tuple

import numpy as np
import pytest

from hvwe.deep_sleep import (
    DeepSleepConfig,
    DeepSleepConsolidator,
    EpisodeData,
    EpisodeObject,
    _rot2_yaw,
)
from hvwe.room_topology import normalize_trajectory_txyz_yaw, segment_rooms_from_structure
from hvwe.sdk import RightHemisphere


def _make_two_room_grid(
    vs: float = 0.2,
    r1_x: Tuple[float, float] = (0.0, 3.6),
    r2_x: Tuple[float, float] = (4.0, 7.6),
    z_span: Tuple[float, float] = (0.0, 3.2),
    door_z: Tuple[float, float] = (1.2, 2.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build two clean rooms separated by a shared wall at x=3.8 with a doorway."""
    wall_pts = []
    floor_pts = []
    x_min = r1_x[0] - vs
    x_max = r2_x[1] + vs
    z_min = z_span[0] - vs
    z_max = z_span[1] + vs
    xs = np.arange(x_min, x_max + 1e-6, vs)
    zs = np.arange(z_min, z_max + 1e-6, vs)
    wall_x = 0.5 * (r1_x[1] + r2_x[0])

    for x in xs:
        for z in zs:
            on_outer = (
                x <= r1_x[0] - 0.5 * vs
                or x >= r2_x[1] + 0.5 * vs
                or z <= z_span[0] - 0.5 * vs
                or z >= z_span[1] + 0.5 * vs
            )
            on_shared = abs(x - wall_x) <= 0.55 * vs and not (door_z[0] <= z <= door_z[1])
            if on_outer or on_shared:
                wall_pts.append([round(float(x), 3), round(float(z), 3)])
            else:
                floor_pts.append([round(float(x), 3), round(float(z), 3)])

    # Camera walks from Room 1 center through doorway to Room 2 center
    t_steps = np.linspace(0.0, 10.0, 41)
    xs_tr = np.linspace(0.5 * (r1_x[0] + r1_x[1]), 0.5 * (r2_x[0] + r2_x[1]), 41)
    zs_tr = np.full(41, 0.5 * (door_z[0] + door_z[1]))
    traj = np.column_stack([t_steps, xs_tr, np.zeros(41), zs_tr, np.zeros(41)])
    return np.array(wall_pts), np.array(floor_pts), traj


def _transform_episode_se2(
    wall_xz: np.ndarray,
    floor_xz: np.ndarray,
    traj5: np.ndarray,
    objs: list,
    yaw_deg: float,
    t_xz: Tuple[float, float],
):
    R = _rot2_yaw(math.radians(yaw_deg))
    t = np.array(t_xz, dtype=np.float64)
    w_t = wall_xz @ R.T + t[None, :]
    f_t = floor_xz @ R.T + t[None, :]
    tr_t = traj5.copy()
    tr_xz = traj5[:, [1, 3]] @ R.T + t[None, :]
    tr_t[:, 1] = tr_xz[:, 0]
    tr_t[:, 3] = tr_xz[:, 1]
    tr_t[:, 4] = traj5[:, 4] + math.radians(yaw_deg)
    out_objs = []
    for o in objs:
        xz = np.array([o.xyz[0], o.xyz[2]]) @ R.T + t
        out_objs.append(
            EpisodeObject(
                label=o.label,
                xyz=np.array([xz[0], o.xyz[1], xz[1]]),
                size=o.size.copy(),
                confidence=o.confidence,
                obs_count=o.obs_count,
            )
        )
    return w_t, f_t, tr_t, out_objs


def test_1_trajectory_parser_canonicalizes_2_3_5_cols():
    """Case 1: 2-col, 3-col, and 5-col trajectories give identical room segmentation & clip distant rays."""
    w, f, tr5 = _make_two_room_grid()
    # Add distant outlier floor cluster 12m away (simulating window rays)
    far_f = np.array([[18.0 + 0.2 * i, 18.0 + 0.2 * j] for i in range(10) for j in range(10)])
    f_noisy = np.vstack([f, far_f])

    tr3 = tr5[:, 1:4]
    tr2 = tr5[:, [1, 3]]
    assert normalize_trajectory_txyz_yaw(tr5).shape == (len(tr5), 5)
    assert np.allclose(normalize_trajectory_txyz_yaw(tr3)[:, [1, 3]], tr5[:, [1, 3]])
    assert np.allclose(normalize_trajectory_txyz_yaw(tr2)[:, [1, 3]], tr5[:, [1, 3]])

    res5 = segment_rooms_from_structure(w, f_noisy, 0.2, tr5)
    res3 = segment_rooms_from_structure(w, f_noisy, 0.2, tr3)
    res2 = segment_rooms_from_structure(w, f_noisy, 0.2, tr2)
    assert len(res5.rooms) == 2
    assert len(res3.rooms) == 2
    assert len(res2.rooms) == 2
    # Distant 18m cluster must be clipped by traj_max_dist_m for ALL trajectory formats
    for res in (res5, res3, res2):
        assert all(rm.center_xz[0] < 10.0 for rm in res.rooms)


def test_2_saddle_pinch_keeps_l_shape_as_one_room_and_splits_doorway_pair():
    """Case 2: Wide L-shaped room without a doorway pinch stays 1 room; pinched pair splits into 2 + portal + shared_wall."""
    vs = 0.2
    # Wide L-shaped room: 5m x 2.6m + 2.6m x 5m (minimum width 2.6m -> half-width ~1.3m > 0.70m, no pinch!)
    w_l, f_l = [], []
    for x in np.arange(-0.2, 5.4, vs):
        for z in np.arange(-0.2, 5.4, vs):
            in_l = (0.0 <= x <= 5.0 and 0.0 <= z <= 2.6) or (0.0 <= x <= 2.6 and 0.0 <= z <= 5.0)
            near_l = (-0.25 <= x <= 5.25 and -0.25 <= z <= 2.85) or (-0.25 <= x <= 2.85 and -0.25 <= z <= 5.25)
            if in_l:
                f_l.append([round(float(x), 3), round(float(z), 3)])
            elif near_l:
                w_l.append([round(float(x), 3), round(float(z), 3)])
    tr_l = np.array([[0.0, 4.0, 0.0, 1.3, 0.0], [1.0, 1.3, 0.0, 1.3, 0.0], [2.0, 1.3, 0.0, 4.0, 0.0]])
    res_l = segment_rooms_from_structure(w_l, f_l, vs, tr_l)
    assert len(res_l.rooms) == 1

    # Doorway-pinched two-room pair -> 2 rooms + 1 portal + 1 shared_wall
    w2, f2, tr2 = _make_two_room_grid()
    res_2 = segment_rooms_from_structure(w2, f2, vs, tr2)
    assert len(res_2.rooms) == 2
    assert len(res_2.portals) == 1
    assert len(res_2.shared_walls) == 1


def test_3_room_id_invariant_to_yaw_rotation_and_area_rank_swap():
    """Case 3: Rotating Visit 2 by -54.5 deg and swapping which room is larger preserves rm_1_01 & rm_1_02."""
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=True))

    # Visit 1: Room 1 (x: 0..4.0, larger) and partial view of Room 2 (x: 4.4..7.2, far right wall not yet seen)
    w_full, f_full, tr_full = _make_two_room_grid(r1_x=(0.0, 4.0), r2_x=(4.4, 9.6))
    w1 = w_full[w_full[:, 0] <= 7.2]
    f1 = f_full[f_full[:, 0] <= 7.2]
    tr1 = tr_full[tr_full[:, 1] <= 6.2]
    objs1 = [
        EpisodeObject(label="sofa", xyz=np.array([1.8, -0.5, 1.6])),
        EpisodeObject(label="table", xyz=np.array([5.8, -0.5, 1.6])),
    ]
    ep1 = EpisodeData(
        episode_id="v1", space_id=1, timestamp=1.0, objects=objs1,
        wall_xz=w1, floor_xz=f1, camera_trajectory=tr1,
    )
    rep1 = ds.consolidate_episode(ep1)
    assert rep1.rooms_total == 2
    assert rep1.rooms_created == 2
    rooms_v1 = {r.room_id: r for r in ds.get_rooms(1)}
    lms_v1 = {lm.label: lm for lm in ds.get_landmarks(1)}
    sofa_room_v1 = lms_v1["sofa"].room_id
    table_room_v1 = lms_v1["table"].room_id
    assert sofa_room_v1 is not None and table_room_v1 is not None
    assert sofa_room_v1 != table_room_v1

    # Visit 2: Full scan of Room 2 (x: 4.4..8.8 -> now LARGER than Room 1!), rotated by +54.5 deg
    w2, f2, tr2, objs2 = _transform_episode_se2(w_full, f_full, tr_full, objs1, yaw_deg=54.5, t_xz=(2.0, -1.5))
    ep2 = EpisodeData(
        episode_id="v2", space_id=1, timestamp=2.0, objects=objs2,
        wall_xz=w2, floor_xz=f2, camera_trajectory=tr2,
    )
    rep2 = ds.consolidate_episode(ep2)
    assert rep2.alignment.status == "aligned"
    assert rep2.rooms_total == 2
    assert rep2.rooms_matched == 2
    assert rep2.rooms_created == 0

    lms_v2 = {lm.label: lm for lm in ds.get_landmarks(1)}
    assert lms_v2["sofa"].room_id == sofa_room_v1
    assert lms_v2["table"].room_id == table_room_v1
    # Verify area rank actually flipped while room_ids stayed identical
    rooms_v2 = {r.room_id: r for r in ds.get_rooms(1)}
    assert rooms_v1[sofa_room_v1].area_m2 > rooms_v1[table_room_v1].area_m2
    assert rooms_v2[table_room_v1].area_m2 > rooms_v2[sofa_room_v1].area_m2


def test_4_partial_visit_preserves_unvisited_room_and_no_false_missing():
    """Case 4: Visit 2 films only Room 1 -> Room 2 & its landmarks remain intact without MISSING."""
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=False))

    w1, f1, tr1 = _make_two_room_grid()
    ep1 = EpisodeData(
        episode_id="v1", space_id=1, timestamp=1.0,
        objects=[
            EpisodeObject(label="sofa", xyz=np.array([1.8, -0.5, 1.6])),
            EpisodeObject(label="tv", xyz=np.array([5.8, -0.5, 1.6])),
        ],
        wall_xz=w1, floor_xz=f1, camera_trajectory=tr1,
    )
    ds.consolidate_episode(ep1)
    lms1 = {lm.label: lm for lm in ds.get_landmarks(1)}
    r_sofa, r_tv = lms1["sofa"].room_id, lms1["tv"].room_id
    assert r_sofa != r_tv

    # Visit 2: only cells in Room 1 (x <= 3.8)
    w_part = w1[w1[:, 0] <= 3.85]
    f_part = f1[f1[:, 0] <= 3.7]
    tr_part = tr1[tr1[:, 1] <= 3.4]
    ep2 = EpisodeData(
        episode_id="v2_kitchen_only", space_id=1, timestamp=2.0,
        objects=[EpisodeObject(label="sofa", xyz=np.array([1.82, -0.5, 1.58]))],
        wall_xz=w_part, floor_xz=f_part, camera_trajectory=tr_part,
    )
    rep2 = ds.consolidate_episode(ep2)
    assert rep2.rooms_total == 2
    missing = [a for a in rep2.preserved_anomalies if a.get("kind") == "MISSING_LANDMARK"]
    assert missing == []
    rooms2 = {r.room_id: r for r in ds.get_rooms(1)}
    assert rooms2[r_sofa].visits_seen == 2
    assert rooms2[r_tv].visits_seen == 1  # unvisited room preserved without incrementing visits_seen
    lms2 = {lm.label: lm for lm in ds.get_landmarks(1)}
    assert lms2["tv"].room_id == r_tv
    assert lms2["tv"].visits_absent == 0


def test_5_majority_vote_wall_spike_does_not_erode_or_split_room():
    """Case 5: A noisy 1-visit wall spike inside Room 1 is outvoted by floor + trajectory history."""
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=False))

    w1, f1, tr1 = _make_two_room_grid()
    ep1 = EpisodeData(
        episode_id="v1", space_id=1, timestamp=1.0,
        objects=[EpisodeObject(label="sofa", xyz=np.array([1.8, -0.5, 1.6]))],
        wall_xz=w1, floor_xz=f1, camera_trajectory=tr1,
    )
    ep2 = EpisodeData(
        episode_id="v2", space_id=1, timestamp=2.0,
        objects=[EpisodeObject(label="sofa", xyz=np.array([1.8, -0.5, 1.6]))],
        wall_xz=w1, floor_xz=f1, camera_trajectory=tr1,
    )
    ds.consolidate_episode(ep1)
    ds.consolidate_episode(ep2)

    # Visit 3 injects a spurious vertical wall stripe right across Room 1 at x=1.8
    spike_w = np.array([[1.8, round(float(z), 3)] for z in np.arange(0.2, 3.0, 0.2)])
    ep3 = EpisodeData(
        episode_id="v3_noisy", space_id=1, timestamp=3.0,
        objects=[EpisodeObject(label="sofa", xyz=np.array([1.8, -0.5, 1.6]))],
        wall_xz=np.vstack([w1, spike_w]), floor_xz=f1, camera_trajectory=tr1,
    )
    rep3 = ds.consolidate_episode(ep3)
    assert rep3.rooms_total == 2  # NOT split into 3!
    assert rep3.rooms_created == 0


def test_6_cross_room_moved_landmark_and_shared_wall_side_snapping():
    """Case 6: Moving a kettle from Room 1 to Room 2 logs from_room_id/to_room_id; TV near shared wall snaps to its own side."""
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(
        conn, config=DeepSleepConfig(enable_alignment=False, moved_max_geom_dist_m=5.5)
    )

    w1, f1, tr1 = _make_two_room_grid()
    # tv is right next to shared wall (x=3.8) on Room 1's side (x=3.55, z=0.6)
    ep1 = EpisodeData(
        episode_id="v1", space_id=1, timestamp=1.0,
        objects=[
            EpisodeObject(label="kettle", xyz=np.array([1.6, -0.5, 1.6])),
            EpisodeObject(label="tv", xyz=np.array([3.55, -0.5, 0.6])),
            EpisodeObject(label="sofa", xyz=np.array([5.8, -0.5, 1.6])),
        ],
        wall_xz=w1, floor_xz=f1, camera_trajectory=tr1,
    )
    ds.consolidate_episode(ep1)
    lms1 = {lm.label: lm for lm in ds.get_landmarks(1)}
    r1_id = lms1["kettle"].room_id
    r2_id = lms1["sofa"].room_id
    assert r1_id != r2_id
    assert lms1["tv"].room_id == r1_id  # snapped to Room 1 side of shared wall

    # Visit 2: kettle moved from Room 1 (x=1.6) into Room 2 (x=5.6)
    ep2 = EpisodeData(
        episode_id="v2", space_id=1, timestamp=2.0,
        objects=[
            EpisodeObject(label="kettle", xyz=np.array([5.6, -0.5, 1.6])),
            EpisodeObject(label="tv", xyz=np.array([3.55, -0.5, 0.6])),
            EpisodeObject(label="sofa", xyz=np.array([5.8, -0.5, 1.6])),
        ],
        wall_xz=w1, floor_xz=f1, camera_trajectory=tr1,
    )
    rep2 = ds.consolidate_episode(ep2)
    moved = [a for a in rep2.preserved_anomalies if a.get("kind") == "MOVED_LANDMARK"]
    assert len(moved) == 1
    assert moved[0]["from_room_id"] == r1_id
    assert moved[0]["to_room_id"] == r2_id
    lms2 = {lm.label: lm for lm in ds.get_landmarks(1)}
    assert lms2["kettle"].room_id == r2_id


def test_7_real_v19_sc_k1_sc_k2_and_v15_sc_long1_integration():
    """Case 7: Real Kaggle v19 (sc_k1 + sc_k2) and v15 (sc_long1) yield 2 persistent rooms, zero null IDs, room_breakdown."""
    p1 = "/tmp/hvwe_kaggle_v19_out/sc_k1_graph.json"
    p2 = "/tmp/hvwe_kaggle_v19_out/sc_k2_graph.json"
    pl = "/tmp/hvwe_kaggle_v15_out/sc_long1_graph.json"
    if not (os.path.exists(p1) and os.path.exists(p2)):
        pytest.skip("Real v19 Kaggle artifacts not present on disk")

    def _load_ep(path: str, eid: str, ts: float) -> EpisodeData:
        G = json.load(open(path))
        st = G.get("structure") or {}
        objs = [
            EpisodeObject(
                label=o.get("label", "unknown"),
                xyz=o["xyz"],
                size=o.get("size") or [0.4, 0.4, 0.4],
                confidence=float(o.get("confidence", 0.85)),
                obs_count=int(o.get("hits", 1) or 1),
            )
            for o in G.get("confirmed_objects", [])
        ]
        return EpisodeData(
            episode_id=eid,
            space_id=1,
            timestamp=ts,
            objects=objs,
            camera_trajectory=np.array(G.get("camera_trajectory") or [], dtype=float),
            wall_xz=np.array(st.get("wall_xz") or [], dtype=float).reshape(-1, 2),
            floor_xz=np.array(st.get("floor_xz") or [], dtype=float).reshape(-1, 2),
            voxel_size_m=float(st.get("voxel_size_m", 0.2) or 0.2),
            floor_y_world=float(st["floor_y_world"]) if st.get("floor_y_world") is not None else None,
            geometry_mode="pose_6dof",
        )

    hemi = RightHemisphere(memory_path=":memory:", lightweight=True)
    try:
        ep1 = _load_ep(p1, "sc_k1", 1.0)
        ep2 = _load_ep(p2, "sc_k2", 2.0)
        res = hemi.sleep_consolidate(episodes=[ep1, ep2])

        topo = res["room_topology"]
        assert topo["n_rooms"] == 2
        all_lids = [lid for rm in topo["rooms"] for lid in rm["landmark_ids"]]
        assert len(all_lids) > 0
        assert all(isinstance(lid, str) and lid.startswith("lm_1_") for lid in all_lids)

        # BayesianSleep ticket carries room_breakdown & worst_room_id
        bs = res["bayesian_sleep"]
        if bs and bs.get("tickets"):
            t0 = bs["tickets"][0]
            assert t0.get("room_breakdown")
            assert t0.get("worst_room_id") in {rm["room_id"] for rm in topo["rooms"]}

        # Also check v15 sc_long1 gives 2 clean rooms
        if os.path.exists(pl):
            G_l = json.load(open(pl))
            st_l = G_l["structure"]
            rl = segment_rooms_from_structure(
                st_l["wall_xz"], st_l["floor_xz"], st_l.get("voxel_size_m", 0.2), G_l["camera_trajectory"]
            )
            assert len(rl.rooms) == 2
    finally:
        hemi.close()
