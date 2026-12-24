"""Pure-CPU unit tests for 2D geometric room, portal, and shared-wall segmentation."""
from __future__ import annotations

import numpy as np

from hvwe.room_topology import segment_rooms_from_structure


def _build_two_rooms_with_shared_wall_and_corridor(vs: float = 0.2):
    """Build two 3.6m x 3.2m rooms sharing a middle wall, connected by a 0.8m corridor on the left."""
    wall_pts = []
    floor_pts = []
    # Grid x in [0, 5.0], z in [0, 7.0]
    xs = np.arange(0.0, 5.0 + 1e-6, vs)
    zs = np.arange(0.0, 7.0 + 1e-6, vs)
    for x in xs:
        for z in zs:
            # Outer walls
            if x <= 0.21 or x >= 4.79 or z <= 0.21 or z >= 6.79:
                wall_pts.append([x, z])
                continue
            # Shared horizontal wall at z in [3.2, 3.6] for x >= 1.2 (leaving corridor x in (0.2, 1.2) on left)
            if 3.19 <= z <= 3.61 and x >= 1.19:
                wall_pts.append([x, z])
                continue
            floor_pts.append([x, z])

    # Camera trajectory walking from room 1 (bottom) -> corridor -> room 2 (top) -> back
    traj = [
        [0.0, 2.5, 0.0, 1.6, 0.0],
        [5.0, 0.7, 0.0, 1.6, 0.0],
        [10.0, 0.7, 0.0, 3.4, 0.0],
        [15.0, 0.7, 0.0, 5.2, 0.0],
        [20.0, 2.5, 0.0, 5.2, 0.0],
        [25.0, 0.7, 0.0, 5.2, 0.0],
        [30.0, 0.7, 0.0, 3.4, 0.0],
        [35.0, 2.5, 0.0, 1.6, 0.0],
    ]
    objs = [
        {"id": "sofa_1", "xyz": [3.0, -0.5, 1.5]},
        {"id": "desk_2", "xyz": [3.0, -0.5, 5.5]},
    ]
    return wall_pts, floor_pts, traj, objs


def test_two_rooms_shared_wall_and_corridor_portal():
    """Two adjacent rooms with a shared wall and side corridor split cleanly into 2 rooms + 1 portal + 1 shared wall."""
    wall_pts, floor_pts, traj, objs = _build_two_rooms_with_shared_wall_and_corridor()
    res = segment_rooms_from_structure(
        wall_xz=wall_pts,
        floor_xz=floor_pts,
        voxel_size_m=0.2,
        camera_trajectory=traj,
        objects=objs,
    )
    assert len(res.rooms) == 2
    assert len(res.portals) == 1
    assert len(res.shared_walls) == 1
    sw = res.shared_walls[0]
    assert sw.length_m >= 2.5
    # Objects split into different rooms
    obj_sets = [set(r.object_ids) for r in res.rooms]
    assert {"sofa_1"} in obj_sets and {"desk_2"} in obj_sets
    # Trajectory records both crossings (room A -> room B -> room A)
    assert len(res.trajectory_transitions) == 2
    assert res.trajectory_transitions[0]["from_room"] != res.trajectory_transitions[0]["to_room"]
    assert res.trajectory_transitions[1]["to_room"] == res.trajectory_transitions[0]["from_room"]


def test_single_open_room_stays_one_room():
    """One open rectangular room with no internal wall stays a single room."""
    vs = 0.2
    wall_pts = []
    floor_pts = []
    for x in np.arange(0.0, 4.0 + 1e-6, vs):
        for z in np.arange(0.0, 4.0 + 1e-6, vs):
            if x <= 0.21 or x >= 3.79 or z <= 0.21 or z >= 3.79:
                wall_pts.append([x, z])
            else:
                floor_pts.append([x, z])
    res = segment_rooms_from_structure(wall_xz=wall_pts, floor_xz=floor_pts, voxel_size_m=vs)
    assert len(res.rooms) == 1
    assert len(res.portals) == 0
    assert len(res.shared_walls) == 0
