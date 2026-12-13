# -*- coding: utf-8 -*-
"""
opf_hsi.illumination —— 由 LiDAR 点云计算逐点光照几何（hpf_v1 新增）
=====================================================================

这里的量只由点云几何和太阳方向决定，与光谱观测无关，因此可作为留一视角验证中的预测变量。

1. 方向可见度（shadow map / burial depth）
   对单位方向 d（指向光源，“目标 → 太阳/天空”），把点投影到垂直于 d 的平面上，按格网 g（默认 0.10 m）
   记录每格中沿 d 最靠前（最接近光源）的坐标 T，再做 (2r+1)×(2r+1) 最大值滤波填补点云空隙。
   点 p 的埋深 δ_p(d) = T(cell_p) − p·d ≥ 0；可见度 v_p(d) = exp(−max(δ_p − δ_tol, 0) / τ)（τ = 0.5 m；
   δ_tol = 0.10 m 抵消格网离散化给受光表面带来的虚假埋深）。
   δ = 0 表示 p 位于沿 d 的第一层表面上（直接受光）；δ 越大，越深地埋在冠层内部。
2. 太阳可见度 s_p = v_p(d_sun)：方向夹角小于 group_deg 的场景共用一张阴影图。
3. 天空可视因子（余弦加权）SVF_p = Σ_j w_j v_p(ω_j)：上半球 4 个天顶角环带（10°/30°/50°/65°，
   方位数 6/12/16/20，共 54 个方向），w_j ∝ ∫cosθ sinθ dθ dφ（各向同性天空对水平受体的漫射辐照度权重），Σw = 1。
   SVF 描述散射天空光能到达该点的比例；1 − SVF 近似为被周围植被遮挡、接收冠层多次散射光的比例。
4. 冠层深度 = 局部冠层顶面（1 m 格网最高点，3×3 最大值滤波）− z；
   离地高度 = z − 局部地面（2 m 格网 1% 分位高度，空格网取最近值，5×5 最小值滤波）。
5. 冠层顶面 / 地面法向（surface_normals_grid）：平滑后的 1 m 冠层顶面与 2 m 地面的梯度。
6. 边缘距离：点到点云平面包围盒边界的距离。斜向光线在点云范围外没有遮挡物，
   距边界小于“埋深 × tanθ”的点会高估可见度（只影响边缘带）。
"""
from __future__ import annotations

import math

import numpy as np


def _frame(d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(d, dtype=np.float64)
    d = d / max(1e-12, float(np.linalg.norm(d)))
    a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    return e1, e2, d


def burial_depth(loc: np.ndarray, d, grid_m: float = 0.10, dilate: int = 1) -> np.ndarray:
    """沿方向 d（指向光源）的埋深 δ ≥ 0（m），float32。loc 为局部坐标 (N,3)。"""
    import cv2
    e1, e2, d = _frame(d)
    P = np.asarray(loc, dtype=np.float64)
    a = P @ e1
    b = P @ e2
    h = (P @ d).astype(np.float32)
    ia = np.floor((a - a.min()) / grid_m).astype(np.int64)
    ib = np.floor((b - b.min()) / grid_m).astype(np.int64)
    na, nb = int(ia.max()) + 1, int(ib.max()) + 1
    T = np.full(na * nb, -1e9, dtype=np.float32)
    np.maximum.at(T, ia * nb + ib, h)
    T = T.reshape(na, nb)
    if dilate > 0:
        T = cv2.dilate(T, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return np.maximum(T[ia, ib] - h, 0.0).astype(np.float32)


def visibility(depth: np.ndarray, tau_m: float, tol_m: float = 0.0) -> np.ndarray:
    """v = exp(−max(δ − tol, 0)/τ)。tol 抵消格网离散化（每格取最高点 + 3×3 最大值滤波）对受光表面造成的
    虚假埋深：倾斜于光线的平面在 0.10 m 格网上会得到约 0.05–0.1 m 的 δ，tol = 0.10 m 时受光表面 v ≈ 1。"""
    d = np.maximum(np.asarray(depth, dtype=np.float32) - float(tol_m), 0.0)
    return np.exp(-d / float(tau_m)).astype(np.float32)


def sky_directions(zeniths_deg=(10.0, 30.0, 50.0, 65.0), n_azimuth=(6, 12, 16, 20),
                   ring_edges_deg=(0.0, 20.0, 40.0, 57.5, 72.5)) -> tuple[np.ndarray, np.ndarray]:
    """上半球方向与余弦权重（各向同性天空、水平受体）。返回 (D[n,3], w[n])，Σw = 1。"""
    D, W = [], []
    edges = np.radians(np.asarray(ring_edges_deg, dtype=np.float64))
    for j, (z, n) in enumerate(zip(zeniths_deg, n_azimuth)):
        th = np.radians(float(z))
        w_ring = 0.5 * (np.sin(edges[j + 1]) ** 2 - np.sin(edges[j]) ** 2)   # ∫ cosθ sinθ dθ
        for k in range(int(n)):
            ph = 2.0 * np.pi * (k + 0.5 * (j % 2)) / int(n)
            D.append([np.sin(th) * np.sin(ph), np.sin(th) * np.cos(ph), np.cos(th)])
            W.append(w_ring / int(n))
    W = np.asarray(W, dtype=np.float64)
    return np.asarray(D, dtype=np.float64), W / W.sum()


def sky_view_factor(loc: np.ndarray, tau_m: float = 0.5, grid_m: float = 0.10, dilate: int = 1,
                    tol_m: float = 0.0) -> np.ndarray:
    D, W = sky_directions()
    svf = np.zeros(len(loc), dtype=np.float32)
    for d, w in zip(D, W):
        svf += np.float32(w) * visibility(burial_depth(loc, d, grid_m, dilate), tau_m, tol_m)
    return np.clip(svf, 0.0, 1.0)


def group_directions(dirs: dict, group_deg: float = 0.25) -> tuple[dict, np.ndarray]:
    """按方向夹角把场景分组（贪心：与已有组中心夹角 < group_deg 则并入）。返回 ({scene: 组号}, 组中心方向)。"""
    centers: list[np.ndarray] = []
    members: list[list[np.ndarray]] = []
    gmap = {}
    cos_t = math.cos(math.radians(float(group_deg)))
    for sid in sorted(dirs):
        d = np.asarray(dirs[sid], dtype=np.float64)
        d = d / np.linalg.norm(d)
        best = next((gi for gi, c in enumerate(centers) if float(np.dot(c, d)) >= cos_t), -1)
        if best < 0:
            centers.append(d.copy())
            members.append([d])
            best = len(centers) - 1
        else:
            members[best].append(d)
            m = np.mean(members[best], axis=0)
            centers[best] = m / np.linalg.norm(m)
        gmap[sid] = best
    return gmap, np.asarray(centers)


def canopy_depth_and_hag(loc: np.ndarray, top_grid_m: float = 1.0, ground_grid_m: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """冠层深度（局部冠层顶面以下，m）与离地高度（m）。"""
    import cv2
    from scipy import ndimage
    x, y, z = loc[:, 0].astype(np.float64), loc[:, 1].astype(np.float64), loc[:, 2].astype(np.float32)
    ix = np.floor((x - x.min()) / top_grid_m).astype(np.int64)
    iy = np.floor((y - y.min()) / top_grid_m).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    top = np.full(nx * ny, -1e9, dtype=np.float32)
    np.maximum.at(top, ix * ny + iy, z)
    top = cv2.dilate(top.reshape(nx, ny), np.ones((3, 3), np.uint8))
    depth = np.maximum(top[ix, iy] - z, 0.0).astype(np.float32)
    gx = np.floor((x - x.min()) / ground_grid_m).astype(np.int64)
    gy = np.floor((y - y.min()) / ground_grid_m).astype(np.int64)
    mx, my = int(gx.max()) + 1, int(gy.max()) + 1
    cell = gx * my + gy
    order = np.lexsort((z, cell))
    cs = cell[order]
    first = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    cnt = np.diff(np.r_[first, cs.size])
    pick = order[first + np.minimum((0.01 * cnt).astype(np.int64), cnt - 1)]
    g = np.full(mx * my, np.nan, dtype=np.float32)
    g[cs[first]] = z[pick]
    g = g.reshape(mx, my)
    bad = ~np.isfinite(g)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        g = g[tuple(idx)]
    g = ndimage.minimum_filter(g, size=5, mode='nearest')
    hag = (z - g[gx, gy]).astype(np.float32)
    return depth, hag


def surface_normals_grid(loc: np.ndarray, top_grid_m: float = 1.0, ground_grid_m: float = 2.0,
                         smooth_top_cells: float = 1.0, smooth_ground_cells: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """
    冠层顶面与地面的局部法向（逐点，(N,3)，朝上）：
      冠层顶面 = 1 m 格网最高点（3×3 最大值滤波、空格网取最近值、高斯平滑 σ = 1 格）；
      地面     = 2 m 格网 1% 分位高度（同 canopy_depth_and_hag，高斯平滑 σ = 1.5 格）；
      n = (−∂z/∂x, −∂z/∂y, 1)/‖·‖，在点所在格网处取值。
    用于“树冠尺度的表面朝向与视线夹角”（cos_v_top = n_top·v）和地形坡向。
    """
    import cv2
    from scipy import ndimage
    x, y, z = loc[:, 0].astype(np.float64), loc[:, 1].astype(np.float64), loc[:, 2].astype(np.float32)

    def grid_normals(g, cell_m, sigma):
        bad = ~np.isfinite(g)
        if bad.any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            g = g[tuple(idx)]
        if sigma > 0:
            g = ndimage.gaussian_filter(g.astype(np.float64), sigma, mode='nearest')
        dzdx, dzdy = np.gradient(g, cell_m, cell_m)
        n = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    ix = np.floor((x - x.min()) / top_grid_m).astype(np.int64)
    iy = np.floor((y - y.min()) / top_grid_m).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    top = np.full(nx * ny, -1e9, dtype=np.float32)
    np.maximum.at(top, ix * ny + iy, z)
    top = cv2.dilate(top.reshape(nx, ny), np.ones((3, 3), np.uint8))
    top = np.where(top > -1e8, top, np.nan)
    n_top = grid_normals(top, top_grid_m, smooth_top_cells)[ix, iy].astype(np.float32)
    gx = np.floor((x - x.min()) / ground_grid_m).astype(np.int64)
    gy = np.floor((y - y.min()) / ground_grid_m).astype(np.int64)
    mx, my = int(gx.max()) + 1, int(gy.max()) + 1
    cell = gx * my + gy
    order = np.lexsort((z, cell))
    cs = cell[order]
    first = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    cnt = np.diff(np.r_[first, cs.size])
    pick = order[first + np.minimum((0.01 * cnt).astype(np.int64), cnt - 1)]
    g = np.full(mx * my, np.nan, dtype=np.float32)
    g[cs[first]] = z[pick]
    g = g.reshape(mx, my)
    bad = ~np.isfinite(g)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        g = g[tuple(idx)]
    g = ndimage.minimum_filter(g, size=5, mode='nearest')
    n_gnd = grid_normals(g, ground_grid_m, smooth_ground_cells)[gx, gy].astype(np.float32)
    return n_top, n_gnd


def edge_distance(loc: np.ndarray) -> np.ndarray:
    """点到点云平面包围盒边界的距离（m）。"""
    x, y = loc[:, 0], loc[:, 1]
    return np.minimum.reduce([x - x.min(), x.max() - x, y - y.min(), y.max() - y]).astype(np.float32)
