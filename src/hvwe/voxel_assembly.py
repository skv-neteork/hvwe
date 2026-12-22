import itertools, time
from collections import deque
from typing import Dict, List, Tuple
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

def _rot_matrices_so3() -> List[np.ndarray]:
    mats = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3), dtype=np.int8)
            for i in range(3): m[i, perm[i]] = signs[i]
            if int(round(np.linalg.det(m))) == 1:
                mats.append(m)
    return mats

def _axis_angle_matrix(axis: int, theta: float) -> np.ndarray:
    c, s = float(np.cos(theta)), float(np.sin(theta))
    if axis == 0: return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)
    if axis == 1: return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

def _build_strict_so3_graph(vox: np.ndarray):
    pts0 = np.argwhere(np.asarray(vox) > 0).astype(np.float32)
    if len(pts0) == 0: raise ValueError('piece_grid is empty')
    rel_pts = pts0 - pts0.mean(axis=0)
    mats24 = _rot_matrices_so3()
    states, sig_to_idx, mat_to_state = [], {}, []
    for m in mats24:
        r_pts = np.rint(rel_pts @ m.T).astype(np.int32)
        mn, mx = r_pts.min(axis=0), r_pts.max(axis=0) + 1
        sh = tuple((mx - mn).tolist())
        grid = np.zeros(sh, dtype=np.uint8)
        sh_p = r_pts - mn
        grid[sh_p[:, 0], sh_p[:, 1], sh_p[:, 2]] = 1
        sig = (sh, tuple(mn.tolist()), grid.tobytes())
        if sig not in sig_to_idx:
            sig_to_idx[sig] = len(states)
            states.append({'mask': grid, 'min_rel': mn})
        mat_to_state.append(sig_to_idx[sig])

    transitions: Dict[int, List[dict]] = {i: [] for i in range(len(states))}
    seen_edges = set()
    corners = np.array(list(itertools.product((-0.35, 0.35), repeat=3)), dtype=np.float32)
    dense_rel = (rel_pts[:, None, :] + corners[None, :, :]).reshape(-1, 3)
    for m_idx, m_start in enumerate(mats24):
        s_from = mat_to_state[m_idx]
        for ax in (0, 1, 2):
            for sign in (1, -1):
                r90 = np.rint(_axis_angle_matrix(ax, sign * np.pi * 0.5)).astype(np.int8)
                m_end = r90 @ m_start
                s_to = next(mat_to_state[k] for k, mk in enumerate(mats24) if np.array_equal(mk, m_end))
                if s_to == s_from or (s_from, s_to, ax, sign) in seen_edges: continue
                seen_edges.add((s_from, s_to, ax, sign))
                base_rot = dense_rel @ m_start.T
                arc_list = [np.rint(base_rot @ _axis_angle_matrix(ax, sign*(np.pi*0.5)*(k/6.0)).T).astype(np.int32) for k in range(7)]
                all_arc = np.vstack(arc_list)
                amn, amx = all_arc.min(axis=0), all_arc.max(axis=0) + 1
                agrid = np.zeros(tuple((amx - amn).tolist()), dtype=np.uint8)
                sa = all_arc - amn
                agrid[sa[:, 0], sa[:, 1], sa[:, 2]] = 1
                transitions[s_from].append({'to': s_to, 'axis': ('X','Y','Z')[ax], 'deg': 90*sign, 'swept_mask': agrid, 'swept_min_rel': amn})
    return states, transitions

def _compute_free_map(host: np.ndarray, host_t, mask: np.ndarray, use_gpu: bool) -> np.ndarray:
    HX, HY, HZ = host.shape
    px, py, pz = mask.shape
    if px > HX or py > HY or pz > HZ:
        return np.zeros((0, 0, 0), dtype=bool)
    if use_gpu:
        ker = torch.from_numpy(mask.astype(np.float32)[None, None]).to('cuda')
        ov = F.conv3d(host_t, ker)[0, 0].cpu().numpy()
        return (ov < 0.5)
    vx, vy, vz = HX - px + 1, HY - py + 1, HZ - pz + 1
    fmap = np.ones((vx, vy, vz), dtype=bool)
    for dx, dy, dz in np.argwhere(mask > 0):
        fmap &= (host[dx:dx+vx, dy:dy+vy, dz:dz+vz] < 0.5)
    return fmap

class VoxelAssemblySolver:
    @staticmethod
    def solve_insertion(host_grid: np.ndarray, piece_grid: np.ndarray,
                        start_pos: Tuple[int, int, int], goal_pos: Tuple[int, int, int],
                        prefer_gpu: bool = True) -> dict:
        t0 = time.perf_counter()
        host = (np.asarray(host_grid) > 0).astype(np.float32)
        use_gpu = bool(prefer_gpu and _HAS_TORCH and torch.cuda.is_available())
        dev_name = 'cuda' if use_gpu else 'cpu_numpy'
        host_t = torch.from_numpy(host[None, None]).to('cuda') if use_gpu else None

        states, transitions = _build_strict_so3_graph(piece_grid)
        free_pose = [_compute_free_map(host, host_t, st['mask'], use_gpu) for st in states]
        for edge_list in transitions.values():
            for ed in edge_list:
                ed['free_swept'] = _compute_free_map(host, host_t, ed['swept_mask'], use_gpu)

        sx, sy, sz = int(start_pos[0]), int(start_pos[1]), int(start_pos[2])
        gx, gy, gz = int(goal_pos[0]), int(goal_pos[1]), int(goal_pos[2])
        q, parent = deque(), {}
        for ri, fm in enumerate(free_pose):
            if sx < fm.shape[0] and sy < fm.shape[1] and sz < fm.shape[2] and fm[sx, sy, sz]:
                st_k = (ri, sx, sy, sz)
                parent[st_k] = (None, 'START_OUTSIDE')
                q.append(st_k)

        goal_st, explored = None, 0
        shifts = ((1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1))
        while q:
            cur = q.popleft()
            explored += 1
            ri, cx, cy, cz = cur
            if (cx, cy, cz) == (gx, gy, gz):
                goal_st = cur; break
            fm = free_pose[ri]
            for dx, dy, dz in shifts:
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if 0 <= nx < fm.shape[0] and 0 <= ny < fm.shape[1] and 0 <= nz < fm.shape[2] and fm[nx, ny, nz]:
                    nst = (ri, nx, ny, nz)
                    if nst not in parent:
                        parent[nst] = (cur, 'SHIFT'); q.append(nst)

            mn_from = states[ri]['min_rel']
            piv_x, piv_y, piv_z = cx - int(mn_from[0]), cy - int(mn_from[1]), cz - int(mn_from[2])
            for ed in transitions[ri]:
                nr = ed['to']
                nfm, mn_to = free_pose[nr], states[nr]['min_rel']
                rx, ry, rz = piv_x + int(mn_to[0]), piv_y + int(mn_to[1]), piv_z + int(mn_to[2])
                if not (0 <= rx < nfm.shape[0] and 0 <= ry < nfm.shape[1] and 0 <= rz < nfm.shape[2] and nfm[rx, ry, rz]):
                    continue
                sfm, smn = ed['free_swept'], ed['swept_min_rel']
                ax_i, ay_i, az_i = piv_x + int(smn[0]), piv_y + int(smn[1]), piv_z + int(smn[2])
                if 0 <= ax_i < sfm.shape[0] and 0 <= ay_i < sfm.shape[1] and 0 <= az_i < sfm.shape[2] and sfm[ax_i, ay_i, az_i]:
                    nst = (nr, rx, ry, rz)
                    if nst not in parent:
                        parent[nst] = (cur, f"ROT_{ed['axis']}_{ed['deg']:+d}deg"); q.append(nst)

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if goal_st is None:
            return {'assemblable': False, 'device': dev_name, 'explored_states': explored, 'elapsed_ms': dt_ms}

        chain, node = [], goal_st
        while node is not None:
            prev_node, act_lbl = parent[node]
            chain.append((node, act_lbl))
            node = prev_node
        chain.reverse()

        keyframes, rot_cnt = [], 0
        for step_i, (st_t, act_l) in enumerate(chain):
            if step_i == 0 or act_l.startswith('ROT_') or step_i == len(chain) - 1:
                if act_l.startswith('ROT_'): rot_cnt += 1
                keyframes.append({'step': step_i, 'action': act_l, 'rot_id': st_t[0], 'pos': list(st_t[1:])})
        return {
            'assemblable': True, 'device': dev_name, 'unique_orientations': len(states),
            'total_voxel_steps': len(chain) - 1, 'rotations_required': rot_cnt,
            'explored_states': explored, 'elapsed_ms': dt_ms, 'keyframes': keyframes,
        }
