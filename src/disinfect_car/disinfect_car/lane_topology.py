"""道路层骨架化、孤岛去噪、毛刺剪枝与丁字/十字路口拓扑提取工具。

纯 NumPy + 可选 OpenCV 实现（无 opencv-contrib 依赖），供：
1. vision_lane_node（单帧 BEV 1 像素中心骨架提取）；
2. semantic_map_node（全局 SLAM 道路层去噪、细化、毛刺剪枝与丁字/十字路口识别）。
"""

import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


# 8 邻域偏移（dr, dc, 步长）
_NEIGHBORS_8: Tuple[Tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.41421356),
    (-1, 1, 1.41421356),
    (1, -1, 1.41421356),
    (1, 1, 1.41421356),
)


def zhang_suen_thinning(binary_mask: np.ndarray, max_iters: int = 32) -> np.ndarray:
    """向量化 Zhang-Suen 形态学细化，将任意粗细连通线压为 1 像素宽骨架。

    严格保持 8 连通性、闭环拓扑、丁字路口（3 叉）与十字路口（4 叉）。
    返回 uint8 掩码（0 或 255）。
    """
    if binary_mask.size == 0:
        return np.zeros_like(binary_mask, dtype=np.uint8)

    # 外圈补 1 像素 0 边框，保证边界像素也能正常细化且不越界
    img = np.pad((binary_mask > 0).astype(np.uint8), 1, mode='constant', constant_values=0)

    for _ in range(max_iters):
        changed_any = False
        for step in (0, 1):
            p1 = img[1:-1, 1:-1]
            if not np.any(p1):
                break
            p2 = img[0:-2, 1:-1]
            p3 = img[0:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, 0:-2]
            p8 = img[1:-1, 0:-2]
            p9 = img[0:-2, 0:-2]

            # 8 邻域前景数 B(p1)
            b_cnt = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9

            # 顺时针 0->1 跳变次数 A(p1)
            a_cnt = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if step == 0:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0

            to_remove = (p1 == 1) & (b_cnt >= 2) & (b_cnt <= 6) & (a_cnt == 1) & cond3 & cond4
            if np.any(to_remove):
                p1[to_remove] = 0
                changed_any = True

        if not changed_any:
            break

    # 轻量清理 8 连通骨架的冗余直角阶梯像素（严格保持 8 连通性与全部丁字/十字路口）
    for _ in range(2):
        p1 = img[1:-1, 1:-1]
        p2 = img[0:-2, 1:-1]
        p3 = img[0:-2, 2:]
        p4 = img[1:-1, 2:]
        p5 = img[2:, 2:]
        p6 = img[2:, 1:-1]
        p7 = img[2:, 0:-2]
        p8 = img[1:-1, 0:-2]
        p9 = img[0:-2, 0:-2]
        # 每次仅删严格单侧冗余角（另一侧 3 邻域全为 0），绝不破坏任何交点或连通性
        for cond in (
            (p1 == 1) & (p2 == 1) & (p4 == 1) & (p6 == 0) & (p7 == 0) & (p8 == 0),
            (p1 == 1) & (p2 == 1) & (p8 == 1) & (p4 == 0) & (p5 == 0) & (p6 == 0),
            (p1 == 1) & (p6 == 1) & (p4 == 1) & (p2 == 0) & (p8 == 0) & (p9 == 0),
            (p1 == 1) & (p6 == 1) & (p8 == 1) & (p2 == 0) & (p3 == 0) & (p4 == 0),
        ):
            if np.any(cond):
                p1[cond] = 0

    return (img[1:-1, 1:-1] * 255).astype(np.uint8)


def _fill_tiny_holes(binary01: np.ndarray, max_hole_pixels: int = 8) -> np.ndarray:
    """填充粗线团内部极小的封闭空洞，防止骨架化产生虚假微型小环；保留真实大环。"""
    if max_hole_pixels <= 0 or binary01.size == 0:
        return binary01
    h, w = binary01.shape
    inv = (binary01 == 0).astype(np.uint8)

    if HAS_CV2 and cv2 is not None:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        out = binary01.copy()
        for lbl in range(1, num):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area > max_hole_pixels:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            # 接触外边界的背景不算内部空洞
            if x0 == 0 or y0 == 0 or (x0 + bw) >= w or (y0 + bh) >= h:
                continue
            out[labels == lbl] = 1
        return out

    # 纯 Python 兜底（无 cv2 时）
    visited = np.zeros_like(inv, dtype=bool)
    out = binary01.copy()
    for r in range(h):
        for c in range(w):
            if inv[r, c] == 0 or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            comp = [(r, c)]
            touches_border = (r == 0 or c == 0 or r == h - 1 or c == w - 1)
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and inv[nr, nc] == 1 and not visited[nr, nc]:
                        visited[nr, nc] = True
                        if nr == 0 or nc == 0 or nr == h - 1 or nc == w - 1:
                            touches_border = True
                        comp.append((nr, nc))
                        q.append((nr, nc))
            if not touches_border and len(comp) <= max_hole_pixels:
                for cr, cc in comp:
                    out[cr, cc] = 1
    return out


def _connected_components_8(binary01: np.ndarray) -> List[List[Tuple[int, int]]]:
    """提取二值图的全部 8 连通分量像素列表。"""
    h, w = binary01.shape
    if HAS_CV2 and cv2 is not None:
        num, labels = cv2.connectedComponents(binary01.astype(np.uint8), connectivity=8)
        comps: List[List[Tuple[int, int]]] = [[] for _ in range(max(0, num - 1))]
        ys, xs = np.nonzero(labels)
        for r, c in zip(ys.tolist(), xs.tolist()):
            comps[int(labels[r, c]) - 1].append((r, c))
        return comps

    visited = np.zeros((h, w), dtype=bool)
    comps = []
    ys, xs = np.nonzero(binary01)
    for r, c in zip(ys.tolist(), xs.tolist()):
        if visited[r, c]:
            continue
        q = deque([(r, c)])
        visited[r, c] = True
        comp = [(r, c)]
        while q:
            cr, cc = q.popleft()
            for dr, dc, _ in _NEIGHBORS_8:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and binary01[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    comp.append((nr, nc))
                    q.append((nr, nc))
        comps.append(comp)
    return comps


def _pixel_neighbors(
    pix_set: Set[Tuple[int, int]], p: Tuple[int, int]
) -> List[Tuple[Tuple[int, int], float]]:
    r, c = p
    out: List[Tuple[Tuple[int, int], float]] = []
    for dr, dc, step in _NEIGHBORS_8:
        nb = (r + dr, c + dc)
        if nb in pix_set:
            out.append((nb, step))
    return out


def prune_skeleton_spurs(
    skel01: np.ndarray,
    min_spur_px: float = 9.0,
    max_passes: int = 8,
) -> np.ndarray:
    """拓扑保真毛刺剪枝：剪除附着在分叉口旁、短于 min_spur_px 的死胡同毛刺。

    专门保护：
    - 长度 >= min_spur_px 的丁字路口（3 叉）和十字路口（4 叉）真实支路；
    - 闭环路段；
    - 正在探索的道路末端（若末端出现极短小分叉，只剪更短那支，不吞主干）。
    """
    ys, xs = np.nonzero(skel01)
    if len(ys) == 0 or min_spur_px <= 0.0:
        return skel01.copy()

    pix_set: Set[Tuple[int, int]] = set(zip(ys.tolist(), xs.tolist()))

    for _ in range(max_passes):
        deg_map = {p: len(_pixel_neighbors(pix_set, p)) for p in pix_set}
        endpoints = [p for p, d in deg_map.items() if d == 1]
        if not endpoints:
            break

        # 从每个端点向内追溯，收集所有在 min_spur_px 之内碰到分叉口 (deg>=3) 的候选毛刺
        candidates: List[Tuple[float, List[Tuple[int, int]], Tuple[int, int]]] = []
        for ep in endpoints:
            branch: List[Tuple[int, int]] = [ep]
            prev: Optional[Tuple[int, int]] = None
            cur = ep
            length = 0.0
            hit_junction: Optional[Tuple[int, int]] = None

            while length < min_spur_px:
                nbs = [(nb, step) for nb, step in _pixel_neighbors(pix_set, cur) if nb != prev]
                if not nbs:
                    break
                # 正常路径像素只有 1 个未访问邻居
                nxt, step = nbs[0]
                length += step
                if deg_map.get(nxt, 0) >= 3:
                    hit_junction = nxt
                    break
                if deg_map.get(nxt, 0) <= 1:
                    # 独立短线段（未挂在分叉口上），交给孤岛过滤处理，不在这里误剪
                    break
                branch.append(nxt)
                prev = cur
                cur = nxt

            if hit_junction is not None and length < min_spur_px:
                candidates.append((length, branch, hit_junction))

        if not candidates:
            break

        # 按长度由短到长逐个修剪；每次修剪前复查交点度数，防止道路末端两支同时被剪
        candidates.sort(key=lambda item: item[0])
        removed_any = False
        for _, branch, junc in candidates:
            if junc not in pix_set:
                continue
            if len(_pixel_neighbors(pix_set, junc)) < 3:
                continue
            for p in branch:
                pix_set.discard(p)
            removed_any = True

        if not removed_any:
            break

    out = np.zeros_like(skel01, dtype=np.uint8)
    for r, c in pix_set:
        out[r, c] = 1
    return out


def _cluster_junctions_and_classify(
    skel01: np.ndarray,
    gx_min: int,
    gy_min: int,
    res: float,
    cluster_radius_px: int = 3,
) -> Tuple[List[Dict[str, Any]], List[Set[Tuple[int, int]]]]:
    """聚类邻近分叉像素（兼容十字路口细化产生的双 Y 结构），统计真实支路数。

    返回 (junctions_list, cluster_pixel_sets)。
    """
    ys, xs = np.nonzero(skel01)
    if len(ys) == 0:
        return [], []
    pix_set: Set[Tuple[int, int]] = set(zip(ys.tolist(), xs.tolist()))
    branch_pts = [p for p in pix_set if len(_pixel_neighbors(pix_set, p)) >= 3]
    if not branch_pts:
        return [], []

    # 1) 将欧氏距离 <= cluster_radius_px 的分叉像素聚为同一路口超节点
    unvisited = set(branch_pts)
    clusters: List[Set[Tuple[int, int]]] = []
    r2_thresh = float(cluster_radius_px * cluster_radius_px)
    while unvisited:
        seed = next(iter(unvisited))
        unvisited.remove(seed)
        cluster = {seed}
        q = deque([seed])
        while q:
            cr, cc = q.popleft()
            to_add = [
                p for p in unvisited
                if (p[0] - cr) ** 2 + (p[1] - cc) ** 2 <= r2_thresh
            ]
            for p in to_add:
                unvisited.remove(p)
                cluster.add(p)
                q.append(p)
        clusters.append(cluster)

    # 2) 对每个路口超节点，取外扩圆盘边界的独立连通出口数作为真实支路数
    junctions: List[Dict[str, Any]] = []
    valid_clusters: List[Set[Tuple[int, int]]] = []
    disc_r = float(cluster_radius_px) + 0.6
    disc_r2 = disc_r * disc_r

    for cluster in clusters:
        mean_r = sum(p[0] for p in cluster) / len(cluster)
        mean_c = sum(p[1] for p in cluster) / len(cluster)

        # 圆盘内的骨架像素
        disc_pix = {
            p for p in pix_set
            if any((p[0] - jr) ** 2 + (p[1] - jc) ** 2 <= disc_r2 for jr, jc in cluster)
        }
        # 紧贴圆盘外缘的骨架出口像素
        exit_pix: Set[Tuple[int, int]] = set()
        for p in disc_pix:
            for nb, _ in _pixel_neighbors(pix_set, p):
                if nb not in disc_pix:
                    exit_pix.add(nb)

        # 对出口像素按 8 邻域聚类，每个连通出口团代表一条独立道路支路
        exit_rem = set(exit_pix)
        arm_angles: List[float] = []
        while exit_rem:
            seed = next(iter(exit_rem))
            exit_rem.remove(seed)
            arm = [seed]
            q = deque([seed])
            while q:
                cr, cc = q.popleft()
                for dr, dc, _ in _NEIGHBORS_8:
                    nb = (cr + dr, cc + dc)
                    if nb in exit_rem:
                        exit_rem.remove(nb)
                        arm.append(nb)
                        q.append(nb)
            # 沿该出口向外走 2~3 步估计更稳健的支路方向角
            ar = sum(p[0] for p in arm) / len(arm)
            ac = sum(p[1] for p in arm) / len(arm)
            ang = math.degrees(math.atan2(ar - mean_r, ac - mean_c))
            arm_angles.append(round(ang, 1))

        n_branches = len(arm_angles)
        if n_branches < 3:
            continue

        arm_angles.sort()
        jtype = 'CROSSROAD' if n_branches >= 4 else 'T_JUNCTION'
        wx = (gx_min + mean_c + 0.5) * res
        wy = (gy_min + mean_r + 0.5) * res
        junctions.append({
            'x': round(wx, 3),
            'y': round(wy, 3),
            'type': jtype,
            'branches': n_branches,
            'angles_deg': arm_angles,
        })
        valid_clusters.append(cluster)

    return junctions, valid_clusters


def _trace_skeleton_segments(
    skel01: np.ndarray,
    gx_min: int,
    gy_min: int,
    res: float,
) -> List[List[List[float]]]:
    """将 1 像素宽骨架追踪为有序折线段，便于上位机平滑绘制与后续拓扑导航。"""
    ys, xs = np.nonzero(skel01)
    if len(ys) == 0:
        return []
    pix_set: Set[Tuple[int, int]] = set(zip(ys.tolist(), xs.tolist()))
    deg_map = {p: len(_pixel_neighbors(pix_set, p)) for p in pix_set}

    def edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    segments_rc: List[List[Tuple[int, int]]] = []

    # 1) 先从所有特殊节点（端点 deg==1 或分叉口 deg>=3）出发追踪每一条边
    special = [p for p, d in deg_map.items() if d != 2]
    for start in special:
        for nb, _ in _pixel_neighbors(pix_set, start):
            ek = edge_key(start, nb)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nb]
            prev = start
            cur = nb
            while deg_map.get(cur, 0) == 2:
                nexts = [p for p, _ in _pixel_neighbors(pix_set, cur) if p != prev]
                if not nexts:
                    break
                nxt = nexts[0]
                ek2 = edge_key(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev = cur
                cur = nxt
            segments_rc.append(chain)

    # 2) 再追踪纯闭环（全由 deg==2 组成的环形道路）
    for p in pix_set:
        if deg_map.get(p, 0) != 2:
            continue
        for nb, _ in _pixel_neighbors(pix_set, p):
            ek = edge_key(p, nb)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [p, nb]
            prev = p
            cur = nb
            while True:
                nexts = [q for q, _ in _pixel_neighbors(pix_set, cur) if q != prev]
                if not nexts:
                    break
                nxt = nexts[0]
                ek2 = edge_key(cur, nxt)
                if ek2 in visited_edges:
                    if nxt == p:
                        chain.append(p)
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev = cur
                cur = nxt
                if cur == p:
                    break
            segments_rc.append(chain)

    # 转世界坐标并轻量抽稀（保留起止点与弯折点）
    out: List[List[List[float]]] = []
    for chain in segments_rc:
        if len(chain) < 2:
            continue
        world_chain: List[List[float]] = []
        for idx, (r, c) in enumerate(chain):
            if idx == 0 or idx == len(chain) - 1 or (idx % 2 == 0):
                wx = (gx_min + c + 0.5) * res
                wy = (gy_min + r + 0.5) * res
                world_chain.append([round(wx, 3), round(wy, 3)])
        if len(world_chain) >= 2:
            out.append(world_chain)
    return out


def extract_clean_lane_topology(
    confirmed_cells: Dict[Tuple[int, int], float],
    res: float = 0.02,
    ir_anchors: Optional[Set[Tuple[int, int]]] = None,
    min_component_span_m: float = 0.18,
    min_component_pixels: int = 6,
    spur_prune_length_m: float = 0.18,
    junction_cluster_radius_m: float = 0.06,
    max_export_points: int = 1200,
) -> Dict[str, Any]:
    """从全局置信度稀疏栅格提取净化后的 1 格宽道路骨架、有序折线与丁字/十字路口。

    流程：
    1. 构建紧凑局部二值栅格；
    2. 连通域去孤岛（剔除无红外锚点且跨度过小的漂浮噪点）；
    3. 小核闭运算补 1 格小缝 + 填平粗斑内极小封闭空洞；
    4. Zhang-Suen 细化压为严格 1 格宽（~2cm）细骨架；
    5. 拓扑保真毛刺剪枝（剪除 < spur_prune_length_m 的旁支毛刺，完整保留丁字/十字路口与闭环）；
    6. 二次孤岛清理 + 路口分类（T_JUNCTION / CROSSROAD）+ 有序折线追踪。
    """
    if not confirmed_cells:
        return {
            'points': [],
            'segments': [],
            'junctions': [],
        }

    anchors = ir_anchors or set()
    gxs = [c[0] for c in confirmed_cells]
    gys = [c[1] for c in confirmed_cells]
    pad = 2
    gx_min = min(gxs) - pad
    gy_min = min(gys) - pad
    w = max(gxs) - gx_min + pad + 1
    h = max(gys) - gy_min + pad + 1

    # 防极端异常坐标导致超大内存分配
    if w <= 0 or h <= 0 or (w * h) > 2_000_000:
        pts_fallback = []
        for (gx, gy), score in list(confirmed_cells.items())[:max_export_points]:
            pts_fallback.append([
                round((gx + 0.5) * res, 3),
                round((gy + 0.5) * res, 3),
                round(min(1.0, score / 6.0), 2),
            ])
        return {'points': pts_fallback, 'segments': [], 'junctions': []}

    grid = np.zeros((h, w), dtype=np.uint8)
    for (gx, gy) in confirmed_cells:
        grid[gy - gy_min, gx - gx_min] = 1

    # 1) 初次连通域去孤岛（先清掉悬浮杂斑，避免闭运算把邻近杂斑粘连起来）
    filtered = np.zeros_like(grid)
    for comp in _connected_components_8(grid):
        rs = [p[0] for p in comp]
        cs = [p[1] for p in comp]
        span_m = math.hypot(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1) * res
        has_anchor = any((gx_min + c, gy_min + r) in anchors for r, c in comp)
        if has_anchor or (len(comp) >= min_component_pixels and span_m >= min_component_span_m):
            for r, c in comp:
                filtered[r, c] = 1

    if not np.any(filtered):
        return {'points': [], 'segments': [], 'junctions': []}

    # 2) 小半径闭运算桥接 1 格小断点 + 填充粗斑内极小封闭空洞
    if HAS_CV2 and cv2 is not None:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = (cv2.morphologyEx(filtered * 255, cv2.MORPH_CLOSE, k3) > 0).astype(np.uint8)
    else:
        closed = filtered
    closed = _fill_tiny_holes(closed, max_hole_pixels=8)

    # 3) Zhang-Suen 细化为严格 1 像素宽单线骨架
    skel = (zhang_suen_thinning(closed * 255) > 0).astype(np.uint8)

    # 4) 拓扑保真毛刺剪枝（保留丁字/十字路口与闭环）
    min_spur_px = max(2.0, spur_prune_length_m / max(1e-4, res))
    skel = prune_skeleton_spurs(skel, min_spur_px=min_spur_px)

    # 5) 细化后二次短孤岛过滤（剔除细化后仍过短且无红外锚点的残留短条）
    clean_skel = np.zeros_like(skel)
    post_min_span = min_component_span_m * 0.85
    for comp in _connected_components_8(skel):
        rs = [p[0] for p in comp]
        cs = [p[1] for p in comp]
        span_m = math.hypot(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1) * res
        has_anchor = any(
            (gx_min + c + ox, gy_min + r + oy) in anchors
            for r, c in comp
            for ox in (-1, 0, 1)
            for oy in (-1, 0, 1)
        )
        if has_anchor or span_m >= post_min_span:
            for r, c in comp:
                clean_skel[r, c] = 1

    if not np.any(clean_skel):
        return {'points': [], 'segments': [], 'junctions': []}

    # 6) 识别丁字路口与十字路口
    cluster_r_px = max(2, int(round(junction_cluster_radius_m / max(1e-4, res))))
    junctions, _ = _cluster_junctions_and_classify(
        clean_skel, gx_min, gy_min, res, cluster_radius_px=cluster_r_px
    )

    # 7) 追踪有序折线段
    segments = _trace_skeleton_segments(clean_skel, gx_min, gy_min, res)

    # 8) 导出净化骨架点 [[wx, wy, conf], ...]
    ys, xs = np.nonzero(clean_skel)
    points: List[List[float]] = []
    for r, c in zip(ys.tolist(), xs.tolist()):
        gx = gx_min + c
        gy = gy_min + r
        # 取邻域最高分作为骨架点置信度（闭运算桥接点也能继承合理置信度）
        best_score = confirmed_cells.get((gx, gy), 0.0)
        if best_score <= 0.0:
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    best_score = max(best_score, confirmed_cells.get((gx + ox, gy + oy), 0.0))
        conf = round(min(1.0, max(0.35, best_score / 6.0)), 2)
        wx = (gx + 0.5) * res
        wy = (gy + 0.5) * res
        points.append([round(wx, 3), round(wy, 3), conf])

    if len(points) > max_export_points:
        step = max(1, len(points) // max_export_points)
        points = points[::step][:max_export_points]

    return {
        'points': points,
        'segments': segments,
        'junctions': junctions,
    }
