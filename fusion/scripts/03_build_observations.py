# -*- coding: utf-8 -*-
"""
03_build_observations.py —— 多尺度支撑单元的逐视角观测表（hpf_v1 融合第 3 步）
=========================================================================

为什么改成“支撑单元”
--------------------
审稿意见指出：赋给 LiDAR 点的光谱来自一片影像邻域，并非点状测量；相邻点共享同一片影像信息，不能当作相互独立的观测。
本步骤因此显式定义观测的空间支撑（spatial support），并在多个尺度上分别建立互不重叠的支撑单元：

* 支撑单元（support unit）：边长 s 的三维体素内的全部 LiDAR 点。尺度 fusion.scales_m（默认 0.10 / 0.25 / 0.50 /
  1.00 / 2.00 m）：0.10 m ≈ 单个 LiDAR 点（每单元约 1–2 点，“点级”）；0.25 m ≈ ULTRIS X20 Plus 原生光谱像元
  （410×410 原生光谱 → 1886×1886 全色锐化，原生像元 ≈ 4.6 px ≈ 0.24 m，基础尺度 fusion.support_m）；
  0.5–2 m 逐步过渡到枝叶团—树冠尺度。
* 观测 y_ikb：单元 i 在第 k 景、第 b 波段的“足迹平均表观反射率因子”——以单元在影像上的投影为中心、
  物方边长 s（像方边长 s·f/z 像素）的正方形窗口内反射率的面积平均（积分图精确计算，含亚像素边界）。
  所有视角的足迹物方大小相同，因此观测在视角之间可比；同一尺度的相邻单元足迹基本不重叠。
* 反射率量纲：输入是白板定标的反射率产品（光照包括直射 + 天空漫射 + 冠层多次散射），
  本文将这一观测量称为表观方向反射因子（DRF）。

每景处理（可并行、可断点续跑；一次渲染，全部尺度共用）
----------------------------------------------------
1. 可见性：全部点按该景相机做 z-buffer（点溅射 zbuffer_splat_px），点深度 ≤ 该像素最近深度 + 容差
   （zbuffer_depth_tol_m + zbuffer_depth_tol_rel × 深度）才算可见。
2. 单元聚合（每个尺度）：单元内可见点的平均投影 (u, v)（刚性相机）、平均位置与深度；取值位置再加 02 步的局部位移场。
3. 光谱：每个波段在足迹窗口内求面积平均。
4. LiDAR 渲染的足迹组成（与光谱无关，可作为预测变量）：
     f_valid  足迹内有 LiDAR 表面的像素比例
     f_sun    足迹内可见表面的平均太阳可见度（受光比例，几何光学中的“受光组分”）；
              另给出 0.4s、2s 与 s + 0.75 m（“邻域”）窗口的受光比例 f_sun_small / f_sun_mid / f_sun_ctx
     svf_fp   足迹内可见表面的平均天空可视因子（漫射光可达程度）
     p_self / p_fore / p_back  足迹内 P×P 采样点中：深度与单元一致 / 更近（前景遮挡）/ 更远（透过空隙看到背景）的比例
              （深度容差 zbuffer_depth_tol_m + purity_tol_per_m × max(0, s − 0.25) + zbuffer_depth_tol_rel × 深度）
5. 观测几何：单元→相机单位向量、观测天顶角、传感器方位角（格网北顺时针）、相位角（太阳—目标—传感器夹角）、
   斜距、离轴角、像点到主点距离。
6. 权重 w = 配准精度权重 1/(1+(P90/σ)^2) × max(p_self, 0.05)。

输出（<fusion>\\03_observations\\s<尺度>，例如 s0.25）
  units.npz             单元表：点数、质心、表面法向与平面度、冠层顶面/地面法向、平均太阳可见度、SVF、冠层深度、
                        离地高度、强度、边缘距离、空间分块号
  points.npz            点表（仅基础尺度）：每个点所属单元、逐点光照几何（供 04 步写点云）
  scene_<id>.npz        逐景观测（一个单元一行）
  observations_meta.json 波段、尺度、窗口、参数、场景列表与每景统计
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from opf_hsi.common import ensure_dir, get_band_selection, load_config, load_json, observation_dir, save_json, start_log, support_scales
from opf_hsi.envi import open_cube, read_band
from opf_hsi import illumination as ill
from opf_hsi import registration as reg


DEFAULT_OBS_CFG = {
    'workers': 8,
    'dedup_mm': 1.0,                 # 坐标在 1 mm 内完全相同的点视为重复点（1ha.las 中每个点都重复了一次），只保留一个
    'exclude_classes': [],           # 不参与的 LAS 分类（如 [7] 低噪声）；默认全部保留
    'support_m': 0.25,               # 基础尺度：支撑单元边长 = 足迹物方边长（m）
    'scales_m': [0.10, 0.25, 0.50, 1.00, 2.00],   # 多尺度支撑单元（含基础尺度）
    'window_small_factor': 0.4,      # f_sun_small 窗口 = 0.4 s
    'window_mid_factor': 2.0,        # f_sun_mid 窗口 = 2 s
    'ctx_halo_m': 0.75,              # f_sun_ctx 窗口 = s + 0.75 m（传感器点扩散、配准残差与邻域散射的绝对尺度）
    'purity_tol_per_m': 1.0,         # 尺度 > 0.25 m 时纯度深度容差的增量（m / m）
    'border_px': 10,
    'zbuffer_splat_px': 2,
    'zbuffer_depth_tol_m': 0.5,
    'zbuffer_depth_tol_rel': 0.003,
    'purity_samples': 5,             # 足迹纯度：P×P 个采样点
    'use_local_fields': True,
    'max_scene_error_px': 1.5,       # 配准误差中位数超过该值的场景不使用
    'use_failed_scenes': False,
    'registration_sigma_px': 3.0,
    'tile_m': 10.0,                  # 空间分块（用于分块验证）的边长
    'point_tile_fraction': 0.25,     # 点级尺度（scales_m 中 ≤ 0.01 m）：只处理随机抽取的这一比例的 10 m 分块（块内全部点）
    'point_seed': 20261023,
    'cache_tag': '',                 # 预处理缓存子目录后缀（点级配置用单独的缓存，不影响多尺度观测表）
    'normal_k': 24,                  # 单元表面法向：质心 k 近邻 PCA（0.25 m；其他尺度 k ∝ s²，24–400）
    'illumination': {
        'grid_m': 0.10, 'dilate_cells': 1, 'tau_sun_m': 0.5, 'tau_sky_m': 0.5, 'depth_tolerance_m': 0.10, 'sun_group_deg': 0.25,
        'top_grid_m': 1.0, 'ground_grid_m': 2.0,
    },
}

_W: dict = {}


def log(msg: str) -> None:
    print(f'[03 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# =============================================================================
# 波段
# =============================================================================
# Cubert REF 中追加的指数，编号从 1 开始。元组的第二项是除以缩放因子后要减去的偏移。
INDEX_LAYERS = {165: ('NDVI', 1.0), 166: ('RVI', 0.0), 167: ('MSAVI', 1.0), 168: ('NDWI', 1.0)}


def resolve_bands(cfg: dict, wavelengths: list[float], n_cube: int) -> tuple[list[int], list[float]]:
    """返回源文件列号（0-based）和波长。追加的指数没有物理波长，按头文件记为 0。"""
    bc = cfg.get('bands', {}) or {}
    wav = np.zeros(n_cube, dtype=np.float64)
    source = wavelengths[:n_cube]
    wav[:len(source)] = source
    physical = np.flatnonzero(np.isfinite(wav) & (wav > 0))
    if str(bc.get('mode', 'subset')).lower() == 'all':
        idx = physical.tolist()          # 全谱 DRF 使用全部物理波段
    elif bc.get('wavelengths_nm'):       # 兼容旧配置及固定波长的全谱几何准备入口
        if not physical.size:
            raise ValueError('头文件缺少用于匹配波长的反射率波段')
        idx = sorted({int(physical[np.argmin(np.abs(wav[physical] - w))]) for w in map(float, bc['wavelengths_nm'])})
    else:
        idx = get_band_selection(cfg, n_cube, wav)
    if not idx:
        raise ValueError('未选中任何波段')
    for i in idx:
        if not (np.isfinite(wav[i]) and wav[i] > 0):
            if i + 1 not in INDEX_LAYERS:
                raise ValueError(f'第 {i + 1} 波段没有有效波长，也没有对应的指数定义')
            wav[i] = 0.0
    return idx, [float(wav[i]) for i in idx]


def band_average_groups(cfg: dict, idx: list[int], wavelengths: list[float]) -> list[list[int]]:
    """反射率只在物理邻带内平均，指数始终只读其自身。"""
    h = int((cfg.get('bands', {}) or {}).get('average_halfwidth_bands', 0) or 0)
    physical = {i for i, wl in enumerate(wavelengths) if np.isfinite(wl) and wl > 0}
    groups = []
    for i in idx:
        if h > 0 and i in physical:
            groups.append([j for j in range(i - h, i + h + 1) if j in physical])
        else:
            groups.append([i])
    return groups


def band_name(wl: float) -> str:
    return f'R{int(round(wl))}'


# =============================================================================
# 积分图窗口平均（像素中心在整数坐标；窗口 [x-h, x+h]×[y-h, y+h]，边界为亚像素精度）
# =============================================================================
def integral(img: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.integral(np.ascontiguousarray(img, dtype=np.float64))


def box_sum(I: np.ndarray, x: np.ndarray, y: np.ndarray, h: np.ndarray) -> np.ndarray:
    H1, W1 = I.shape

    def F(xx, yy):
        xx = np.clip(xx + 0.5, 0.0, W1 - 1.000001)
        yy = np.clip(yy + 0.5, 0.0, H1 - 1.000001)
        x0 = np.floor(xx).astype(np.int64)
        y0 = np.floor(yy).astype(np.int64)
        fx = xx - x0
        fy = yy - y0
        return (I[y0, x0] * (1 - fx) * (1 - fy) + I[y0, x0 + 1] * fx * (1 - fy)
                + I[y0 + 1, x0] * (1 - fx) * fy + I[y0 + 1, x0 + 1] * fx * fy)

    return F(x + h, y + h) - F(x - h, y + h) - F(x + h, y - h) + F(x - h, y - h)


# =============================================================================
# 准备：点云、去重、支撑单元、光照几何
# =============================================================================
def unit_normals(loc: np.ndarray, centers: np.ndarray, k: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """
    单元质心处的局部表面法向（k 近邻点 PCA 最小特征值方向；朝上）与平面度置信度
        c = (λ1 − λ0) / λ2   （λ0 ≤ λ1 ≤ λ2；平面 → 1，线状（枝条/针叶束）或各向同性点团 → 0；Demantké et al. 2011）。
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(loc.astype(np.float64), leafsize=32, balanced_tree=False, compact_nodes=False)
    n = centers.shape[0]
    normals = np.zeros((n, 3), np.float32)
    conf = np.zeros(n, np.float32)
    step = max(5_000, int(4_800_000 // max(k, 1)))          # 控制临时数组（step × k × 3）的大小
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        _, idx = tree.query(centers[i0:i1].astype(np.float64), k=k, workers=-1)
        nb = loc[idx].astype(np.float64)
        nb -= nb.mean(axis=1, keepdims=True)
        cov = np.einsum('nki,nkj->nij', nb, nb) / max(1, k - 1)
        vals, vecs = np.linalg.eigh(cov)
        v = vecs[:, :, 0]
        normals[i0:i1] = (v * np.where(v[:, 2:3] < 0, -1.0, 1.0)).astype(np.float32)
        lam = np.maximum(vals, 0.0)
        conf[i0:i1] = np.clip((lam[:, 1] - lam[:, 0]) / np.maximum(lam[:, 2], 1e-12), 0, 1).astype(np.float32)
    return normals, conf


def scale_key(s_: float) -> str:
    return f'{float(s_):.2f}'


def windows_for_scale(oc: dict, s_: float) -> dict:
    """f_sun 的附加窗口（物方边长，m）。"""
    return {'small': round(float(oc['window_small_factor']) * s_, 4), 'mid': round(float(oc['window_mid_factor']) * s_, 4),
            'ctx': round(s_ + float(oc['ctx_halo_m']), 4)}


POINT_SCALE_MAX = 0.0101            # 尺度 ≤ 0.01 m 视为点级：每个 LiDAR 点自成一个单元（足迹 = 1 像素）


def is_point_scale(s_: float) -> bool:
    return float(s_) <= POINT_SCALE_MAX


def point_tile_selection(loc: np.ndarray, tile: float, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """点级尺度：随机抽取比例 frac 的 tile × tile 分块（与单元 tile_id 同一格网），返回 (点是否入选, 入选分块号)。"""
    tx = np.floor((loc[:, 0] - loc[:, 0].min()) / tile).astype(np.int64)
    ty = np.floor((loc[:, 1] - loc[:, 1].min()) / tile).astype(np.int64)
    tid = tx * 1000 + ty
    ut = np.unique(tid)
    if frac >= 1.0:
        return np.ones(loc.shape[0], bool), ut
    rng = np.random.default_rng(int(seed))
    k = max(1, int(np.ceil(frac * ut.size)))
    sel = np.sort(rng.permutation(ut)[:k])
    return np.isin(tid, sel), sel


def normal_k_for_scale(oc: dict, s_: float) -> int:
    k0 = int(oc.get('normal_k', 24))
    return int(np.clip(round(k0 * (s_ / 0.25) ** 2), k0, 400))


def prepare(cfg: dict, oc: dict, cams: dict, sj: dict, scales: list, cache_dir: Path) -> dict:
    """点云去重、逐点光照几何（与尺度无关），以及每个尺度的支撑单元表。返回 {尺度: info}（含 '_recomputed'）。"""
    from opf_hsi.pcio import read_points
    t0 = time.time()
    src = Path(str(cfg['paths']['pointcloud']))
    base = float(oc['support_m'])
    sig = {'pointcloud': str(src), 'size': src.stat().st_size, 'mtime': src.stat().st_mtime,
           'scales_m': [float(x) for x in scales], 'support_m': base, 'dedup_mm': float(oc['dedup_mm']),
           'exclude_classes': list(oc['exclude_classes']), 'illumination': oc['illumination'],
           'tile_m': float(oc['tile_m']), 'normal_k': int(oc.get('normal_k', 24)), 'normal_conf': 'planarity',
           'surface_normals': 'v1', 'origin': cams['origin_xyz'],
           'point_tiles': ([float(oc['point_tile_fraction']), int(oc['point_seed'])] if any(is_point_scale(x) for x in scales) else None)}
    sig_path = cache_dir / 'prepare_signature.json'
    need = [cache_dir / 'loc.npy', cache_dir / 'svf.npy', cache_dir / 'sunvis.npy']
    for s_ in scales:
        od = observation_dir(cfg, s_)
        need += [od / 'units.npz', cache_dir / f'unit_s{scale_key(s_)}.npy']
    need.append(observation_dir(cfg, base) / 'points.npz')
    if sig_path.exists() and load_json(sig_path) == json.loads(json.dumps(sig)) and all(p.exists() for p in need):
        log('复用已有的点云预处理结果（各尺度 units.npz / points.npz）')
        info = load_json(cache_dir / 'prepare_info.json')
        info['_recomputed'] = False
        return info

    xyz, fields = read_points(src, keep_fields=True)
    n_in = int(xyz.shape[0])
    keep = np.all(np.isfinite(xyz), axis=1)
    if oc['exclude_classes'] and 'classification' in fields:
        keep &= ~np.isin(np.asarray(fields['classification']), [int(c) for c in oc['exclude_classes']])
    idx = np.flatnonzero(keep)
    n_dup = 0
    if float(oc['dedup_mm']) > 0:
        q = np.round(xyz[idx] / (float(oc['dedup_mm']) * 1e-3)).astype(np.int64)
        kv = np.ascontiguousarray(q).view([('a', np.int64), ('b', np.int64), ('c', np.int64)]).ravel()
        _, first = np.unique(kv, return_index=True)
        n_dup = int(idx.size - first.size)
        idx = idx[np.sort(first)]
    xyz = xyz[idx]
    fields = {k: np.asarray(v)[idx] for k, v in fields.items()}
    origin = np.asarray(cams['origin_xyz'], dtype=np.float64)
    loc = (xyz - origin[None, :]).astype(np.float32)
    log(f'点云 {src.name}：{n_in} 点 → 去除重复 {n_dup}、排除类别后 {loc.shape[0]} 点（{time.time() - t0:.0f}s）')

    # ---- 逐点光照几何（与尺度无关） ----
    ic = oc['illumination']
    sun_dirs = {sid: sj['scenes'][sid]['sun_dir_xyz'] for sid in sj['scenes']
                if np.all(np.isfinite(sj['scenes'][sid].get('sun_dir_xyz', [np.nan])))}
    if not sun_dirs:
        raise SystemExit('scenes.json 中没有有效的太阳方向（请检查 01 步的拍摄时间设置）')
    gmap, centers = ill.group_directions(sun_dirs, float(ic['sun_group_deg']))
    sunvis = np.zeros((len(centers), loc.shape[0]), dtype=np.float16)
    for g, d in enumerate(centers):
        sunvis[g] = ill.visibility(ill.burial_depth(loc, d, float(ic['grid_m']), int(ic['dilate_cells'])),
                                   float(ic['tau_sun_m']), float(ic['depth_tolerance_m'])).astype(np.float16)
    sun_mean = np.mean(sunvis.astype(np.float32), axis=0)
    log(f'太阳可见度：{len(centers)} 个太阳方向组（组内夹角 < {ic["sun_group_deg"]}°）（{time.time() - t0:.0f}s）')
    svf = ill.sky_view_factor(loc, float(ic['tau_sky_m']), float(ic['grid_m']), int(ic['dilate_cells']),
                              float(ic['depth_tolerance_m']))
    log(f'天空可视因子：中位 {np.median(svf):.3f}（{time.time() - t0:.0f}s）')
    depth, hag = ill.canopy_depth_and_hag(loc, float(ic['top_grid_m']), float(ic['ground_grid_m']))
    n_top, n_gnd = ill.surface_normals_grid(loc, float(ic['top_grid_m']), float(ic['ground_grid_m']))
    edge = ill.edge_distance(loc)
    illum_class = np.where(sun_mean >= 0.7, 3, np.where(sun_mean >= 0.1, 2, 1)).astype(np.uint8)
    inten = fields.get('intensity')
    np.save(cache_dir / 'loc.npy', loc)
    np.save(cache_dir / 'svf.npy', svf)
    np.save(cache_dir / 'sunvis.npy', sunvis)

    # ---- 每个尺度的支撑单元 ----
    infos = {}
    tile = float(oc['tile_m'])
    for s_ in scales:
        od = ensure_dir(observation_dir(cfg, s_))
        if is_point_scale(s_):
            # 点级：每个点自成一个单元；只保留随机抽取的分块中的点（其余点 unit = −1，不生成观测）
            psel, ptiles = point_tile_selection(loc, tile, float(oc['point_tile_fraction']), int(oc['point_seed']))
            pidx = np.flatnonzero(psel)
            unit = np.full(loc.shape[0], -1, np.int32)
            unit[pidx] = np.arange(pidx.size, dtype=np.int32)
            nU = int(pidx.size)
            npts = np.ones(nU, np.int64)

            def umean(a):
                return np.asarray(a, dtype=np.float64)[pidx].astype(np.float32)

            def unorm(nv):
                m = np.asarray(nv, dtype=np.float64)[pidx]
                m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
                return m.astype(np.float32)
        else:
            ptiles = None
            vk = np.floor(loc.astype(np.float64) / float(s_)).astype(np.int64)
            vk -= vk.min(axis=0)
            dims = vk.max(axis=0) + 1
            lin = (vk[:, 0] * dims[1] + vk[:, 1]) * dims[2] + vk[:, 2]
            _, unit = np.unique(lin, return_inverse=True)
            unit = unit.astype(np.int32).ravel()
            nU = int(unit.max()) + 1
            npts = np.bincount(unit, minlength=nU)

            def umean(a):
                return (np.bincount(unit, np.asarray(a, dtype=np.float64), minlength=nU) / np.maximum(npts, 1)).astype(np.float32)

            def unorm(nv):
                m = np.column_stack([umean(nv[:, 0]), umean(nv[:, 1]), umean(nv[:, 2])]).astype(np.float64)
                m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
                return m.astype(np.float32)

        cx, cy, cz = umean(loc[:, 0]), umean(loc[:, 1]), umean(loc[:, 2])
        kq = normal_k_for_scale(oc, float(s_))
        nrm, nconf = unit_normals(loc, np.column_stack([cx, cy, cz]), kq)
        nt, ng = unorm(n_top), unorm(n_gnd)
        tx = np.floor((cx - loc[:, 0].min()) / tile).astype(np.int32)
        ty = np.floor((cy - loc[:, 1].min()) / tile).astype(np.int32)
        tile_id = (tx * 1000 + ty).astype(np.int32)
        units = {
            'n_points': npts.astype(np.int32), 'x': cx, 'y': cy, 'z': cz,
            'sun_visibility': umean(sun_mean), 'sky_view_factor': umean(svf),
            'depth_below_canopy_m': umean(depth), 'height_above_ground_m': umean(hag),
            'edge_distance_m': umean(edge), 'tile_id': tile_id,
            'nx': nrm[:, 0], 'ny': nrm[:, 1], 'nz': nrm[:, 2], 'normal_conf': nconf,
            'top_nx': nt[:, 0], 'top_ny': nt[:, 1], 'top_nz': nt[:, 2],
            'gnd_nx': ng[:, 0], 'gnd_ny': ng[:, 1], 'gnd_nz': ng[:, 2],
            'intensity': umean(inten) if inten is not None else np.full(nU, np.nan, np.float32),
        }
        np.savez(od / 'units.npz', **units)
        np.save(cache_dir / f'unit_s{scale_key(s_)}.npy', unit)
        if abs(float(s_) - float(oc['support_m'])) < 1e-9:
            keep_fields = {k: v for k, v in fields.items()
                           if k in ('intensity', 'return_number', 'number_of_returns', 'classification', 'gps_time', 'scan_angle',
                                    'point_source_id', 'user_data', 'Tree_ID')}
            np.savez(od / 'points.npz', xyz=xyz, unit=unit, sun_visibility=sun_mean.astype(np.float32), sky_view_factor=svf,
                     depth_below_canopy_m=depth, height_above_ground_m=hag, illumination_class=illum_class,
                     **{f'src_{k}': v for k, v in keep_fields.items()})
        infos[scale_key(s_)] = {'support_m': float(s_), 'units': nU, 'mean_points_per_unit': float(npts.sum() / max(nU, 1)),
                                'normal_k': kq, 'normal_conf_median': float(np.median(nconf)),
                                'tiles': int(np.unique(tile_id).size), 'point_level': bool(is_point_scale(s_)),
                                'tile_origin_xy': [float(loc[:, 0].min()), float(loc[:, 1].min())], 'tile_m': tile}
        if ptiles is not None:
            infos[scale_key(s_)].update({'point_tiles_selected': [int(t_) for t_ in ptiles],
                                         'point_tile_fraction': float(oc['point_tile_fraction'])})
        log(f'尺度 {float(s_):.2f} m' + ('（点级）' if is_point_scale(s_) else '') + f'：支撑单元 {nU} 个，平均每单元 '
            f'{npts.sum() / max(nU, 1):.2f} 点' + (f'（随机 {len(ptiles)} 个 {tile:g} m 分块）' if ptiles is not None else '')
            + f'；法向 k = {kq}，平面度中位 {np.median(nconf):.2f}（{time.time() - t0:.0f}s）')
    info = {'pointcloud': str(src), 'points_in': n_in, 'points_duplicate_removed': n_dup, 'points_used': int(loc.shape[0]),
            'support_m': float(oc['support_m']), 'scales': infos,
            'units': infos[scale_key(oc['support_m'])]['units'],
            'mean_points_per_unit': infos[scale_key(oc['support_m'])]['mean_points_per_unit'],
            'sun_groups': {sid: int(g) for sid, g in gmap.items()}, 'sun_group_dirs': centers.tolist(),
            'illumination_class_counts': {str(c): int((illum_class == c).sum()) for c in (1, 2, 3)},
            'tile_m': tile, 'svf_median': float(np.median(svf)), 'seconds': float(time.time() - t0)}
    save_json(info, cache_dir / 'prepare_info.json')
    save_json(sig, sig_path)
    info['_recomputed'] = True
    return info


# =============================================================================
# 逐景处理（工作进程）
# =============================================================================
def _worker_init(cache_dir: str, oc: dict, scales: list) -> None:
    import warnings
    warnings.filterwarnings('ignore')
    cd = Path(cache_dir)
    _W['loc'] = np.load(cd / 'loc.npy').astype(np.float64)
    _W['units'] = {scale_key(s_): np.load(cd / f'unit_s{scale_key(s_)}.npy') for s_ in scales}
    _W['svf'] = np.load(cd / 'svf.npy')
    _W['sunvis'] = np.load(cd / 'sunvis.npy', mmap_mode='r')
    _W['oc'] = oc


def write_empty_scene(path: Path, band_count: int) -> None:
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, unit=np.empty(0, np.int32), vals=np.empty((0, band_count), np.float32))
    tmp.replace(path)


def _task_scene(p: dict) -> dict:
    t0 = time.time()
    oc = _W['oc']
    loc = _W['loc']
    sid = p['scene_id']
    intr = reg.CameraIntrinsics(**p['intr'])
    R = np.asarray(p['R'], dtype=np.float64)
    C = np.asarray(p['C'], dtype=np.float64)
    W, H = intr.width, intr.height
    rr = reg.render_points(loc, R, C, intr, attrs=None, splat_px=int(oc['zbuffer_splat_px']),
                           depth_tol_rel=0.01, depth_tol_abs=0.3)
    depth, index = rr.depth, rr.index
    u, v, z = reg.project_points(loc, R, C, intr)
    b = float(oc['border_px'])
    ok = np.isfinite(u) & np.isfinite(v) & (z > 0.5) & (u >= b) & (v >= b) & (u <= W - 1 - b) & (v <= H - 1 - b)
    ids = np.flatnonzero(ok)
    iu = np.clip(np.rint(u[ids]).astype(np.int64), 0, W - 1)
    iv = np.clip(np.rint(v[ids]).astype(np.int64), 0, H - 1)
    dz = z[ids] - depth[iv, iu]
    vis = np.isfinite(dz) & (dz <= float(oc['zbuffer_depth_tol_m']) + float(oc['zbuffer_depth_tol_rel']) * z[ids])
    ids = ids[vis]
    if ids.size == 0:
        for path in p['out_paths'].values():
            write_empty_scene(Path(path), len(p['bands']))
        return {'scene_id': sid, 'n_points_visible': 0, 'scales': {}, 'seconds': time.time() - t0}
    us, vs = u[ids].astype(np.float64), v[ids].astype(np.float64)
    if p.get('field_path'):
        with np.load(p['field_path']) as zf:
            dd = reg.sample_displacement_field(zf['fx'].astype(np.float32), zf['fy'].astype(np.float32),
                                               np.column_stack([us, vs]), int(zf['grid_px']))
        us = us + dd[:, 0]
        vs = vs + dd[:, 1]
    f_px = float(intr.fx)
    valid = index >= 0
    safe = np.where(valid, index, 0)
    Iv = integral(valid.astype(np.float64))
    sv = np.asarray(_W['sunvis'][int(p['sun_group'])], dtype=np.float32)
    Isun = integral(np.where(valid, sv[safe], 0.0))
    Isvf = integral(np.where(valid, _W['svf'][safe], 0.0))
    sun = np.asarray(p['sun_dir'], dtype=np.float64)
    fwd = R[2]
    P_ = max(2, int(oc['purity_samples']))
    offs = (np.arange(P_) + 0.5) / P_ * 2.0 - 1.0
    nn = float(P_ * P_)
    per = {}
    for s_ in p['scales']:
        key = scale_key(s_)
        unit = _W['units'][key]
        # ---- 单元聚合（点级尺度只含入选分块的点：unit = −1 的点跳过） ----
        uv_ = unit[ids]
        keep_ = uv_ >= 0
        if keep_.all():
            ids_s, us_s, vs_s = ids, us, vs
        else:
            ids_s, us_s, vs_s, uv_ = ids[keep_], us[keep_], vs[keep_], uv_[keep_]
        if ids_s.size == 0:
            per[key] = None
            continue
        uq, inv = np.unique(uv_, return_inverse=True)
        nvis = np.bincount(inv)

        def gm(a):
            return np.bincount(inv, np.asarray(a, dtype=np.float64)) / nvis

        U, V, US, VS, Z = gm(u[ids_s]), gm(v[ids_s]), gm(us_s), gm(vs_s), gm(z[ids_s])
        P = np.column_stack([gm(loc[ids_s, 0]), gm(loc[ids_s, 1]), gm(loc[ids_s, 2])])
        ok2 = (US >= b) & (VS >= b) & (US <= W - 1 - b) & (VS <= H - 1 - b)
        uq, nvis, U, V, US, VS, Z, P = uq[ok2], nvis[ok2], U[ok2], V[ok2], US[ok2], VS[ok2], Z[ok2], P[ok2]
        h = np.maximum(0.5 * float(s_) * f_px / Z, 0.5)
        # ---- LiDAR 渲染的足迹组成（刚性几何） ----
        nv = box_sum(Iv, U, V, h)
        area = 4.0 * h * h
        f_sun = box_sum(Isun, U, V, h) / np.maximum(nv, 1e-9)
        svf_fp = box_sum(Isvf, U, V, h) / np.maximum(nv, 1e-9)
        win = {}
        for wn, wm in windows_for_scale(oc, float(s_)).items():
            h2 = np.maximum(0.5 * wm * f_px / Z, 0.5)
            win[wn] = np.clip(box_sum(Isun, U, V, h2) / np.maximum(box_sum(Iv, U, V, h2), 1e-9), 0, 1)
        # 纯度：P×P 采样点上的深度与单元深度比较
        tol = (float(oc['zbuffer_depth_tol_m']) + float(oc['purity_tol_per_m']) * max(0.0, float(s_) - 0.25)
               + float(oc['zbuffer_depth_tol_rel']) * Z)
        n_self = np.zeros(uq.size)
        n_fore = np.zeros(uq.size)
        n_back = np.zeros(uq.size)
        for oy in offs:
            yy = np.clip(np.rint(V + oy * h).astype(np.int64), 0, H - 1)
            for ox in offs:
                xx = np.clip(np.rint(U + ox * h).astype(np.int64), 0, W - 1)
                d_ = depth[yy, xx]
                fin = np.isfinite(d_)
                n_self += fin & (np.abs(d_ - Z) <= tol)
                n_fore += fin & (d_ < Z - tol)
                n_back += fin & (d_ > Z + tol)
        # ---- 观测几何 ----
        vvec = C[None, :] - P
        rng = np.linalg.norm(vvec, axis=1)
        vvec /= np.maximum(rng, 1e-9)[:, None]
        cos_g = np.clip(vvec @ sun, -1.0, 1.0)
        off_axis = np.degrees(np.arccos(np.clip(-(vvec @ fwd), -1.0, 1.0)))
        rimg = np.hypot(US - intr.cx, VS - intr.cy)
        p_self = n_self / nn
        w = float(p['w_reg']) * np.maximum(p_self, 0.05)
        per[key] = {
            'unit': uq.astype(np.int32), 'n_vis': np.minimum(nvis, 32767).astype(np.int16),
            'u': U.astype(np.float32), 'v': V.astype(np.float32), 'us': US.astype(np.float32), 'vs': VS.astype(np.float32),
            'z_cam': Z.astype(np.float32), 'h_px': h.astype(np.float32), 'range_m': rng.astype(np.float32),
            'vx': vvec[:, 0].astype(np.float32), 'vy': vvec[:, 1].astype(np.float32), 'vz': vvec[:, 2].astype(np.float32),
            'cos_phase': cos_g.astype(np.float32), 'off_axis_deg': off_axis.astype(np.float32), 'r_img_px': rimg.astype(np.float32),
            'f_valid': np.clip(nv / area, 0, 1).astype(np.float32), 'f_sun': np.clip(f_sun, 0, 1).astype(np.float32),
            'f_sun_small': win['small'].astype(np.float16), 'f_sun_mid': win['mid'].astype(np.float16),
            'f_sun_ctx': win['ctx'].astype(np.float16),
            'svf_fp': np.clip(svf_fp, 0, 1).astype(np.float32),
            'p_self': p_self.astype(np.float32), 'p_fore': (n_fore / nn).astype(np.float32), 'p_back': (n_back / nn).astype(np.float32),
            'w': w.astype(np.float32), 'vals': np.empty((uq.size, len(p['bands'])), dtype=np.float32),
            '_US': US, '_VS': VS, '_h': h,
        }
    # ---- 光谱（真实影像，位移场改正后的位置；每个波段一次积分图，全部尺度共用） ----
    cube, inter = open_cube(p['info'])
    scale = float(p['scale']) or 1.0
    groups = p.get('band_groups') or [[i] for i in p['bands']]
    offsets = p.get('band_offsets') or [0.0] * len(groups)
    for j, (grp, offset) in enumerate(zip(groups, offsets)):
        plane = np.mean([read_band(cube, inter, int(b_)).astype(np.float64) for b_ in grp], axis=0) / scale
        if offset:
            plane -= offset
        I = integral(plane)
        for key, d in per.items():
            if d is None:
                continue
            d['vals'][:, j] = box_sum(I, d['_US'], d['_VS'], d['_h']) / (4.0 * d['_h'] * d['_h'])
    cube.close()
    stats = {}
    for key, d in per.items():
        out_path = Path(p['out_paths'][key])
        if d is None:          # 该景中没有入选分块的可见点：写一个空表
            write_empty_scene(out_path, len(p['bands']))
            stats[key] = {'n_units': 0, 'frac_clear': 0.0}
            continue
        h = d.pop('_h')
        d.pop('_US')
        d.pop('_VS')
        tmp = out_path.with_suffix('.tmp.npz')
        np.savez(tmp, **d)
        tmp.replace(out_path)
        stats[key] = {'n_units': int(d['unit'].size), 'median_h_px': float(np.median(h)),
                      'median_range_m': float(np.median(d['range_m'])), 'median_p_self': float(np.median(d['p_self'])),
                      'frac_clear': float(np.mean((d['p_self'] >= 0.5) & (d['f_valid'] >= 0.9))),
                      'median_f_sun': float(np.median(d['f_sun']))}
    return {'scene_id': sid, 'n_points_visible': int(ids.size), 'scales': stats, 'seconds': float(time.time() - t0)}


# =============================================================================
# 主流程
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 融合第 3 步：多尺度支撑单元的逐视角观测表')
    ap.add_argument('--config', required=True)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--fresh', action='store_true', help='重新计算全部场景（默认跳过已完成的场景）')
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config(args.config)
    start_log(cfg, '03_build_observations')
    oc = deep_merge(DEFAULT_OBS_CFG, cfg.get('fusion', {}) or {})
    if args.workers is not None:
        oc['workers'] = int(args.workers)
    cfg.setdefault('fusion', {})['scales_m'] = oc['scales_m']
    scales = support_scales(cfg)
    cache_dir = ensure_dir(Path(cfg['dirs']['cache']) / ('observations' + (f'_{oc["cache_tag"]}' if oc.get('cache_tag') else '')))
    for s_ in scales:
        ensure_dir(observation_dir(cfg, s_))
    sj = load_json(Path(cfg['dirs']['scenes']) / 'scenes.json')
    reg_dir = Path(cfg['dirs']['registration'])
    cams = load_json(reg_dir / 'cameras.json')
    origin = np.asarray(cams['origin_xyz'], dtype=np.float64)

    info = prepare(cfg, oc, cams, sj, scales, cache_dir)
    fresh = bool(args.fresh) or bool(info.pop('_recomputed', False))
    if fresh and not args.fresh:
        log('点云预处理参数或数据有变化：全部场景重新计算')

    # ---- 场景与波段 ----
    use, screened = [], []
    for sid in sorted(sj['scenes']):
        cam = cams['scenes'].get(sid)
        if cam is None:
            continue
        if not str(cam['status']).startswith('registered') and not bool(oc['use_failed_scenes']):
            continue
        err = cam.get('final_error_px', cam.get('cv_median_px'))
        if oc['max_scene_error_px'] is not None and err is not None and float(err) > float(oc['max_scene_error_px']):
            screened.append((sid, float(err)))
            continue
        p90 = cam.get('final_error_p90_px') or cam.get('cv_p90_px')
        w_reg = 1.0 / (1.0 + (float(p90) / float(oc['registration_sigma_px'])) ** 2) if p90 is not None else 0.2
        use.append((sid, cam, w_reg))
    s0 = sj['scenes'][use[0][0]]
    bands, wls = resolve_bands(cfg, s0.get('wavelengths', []), int(s0['bands']))
    band_groups = band_average_groups(cfg, bands, s0.get('wavelengths', []))
    layers = [(band_name(wl), 0.0) if wl > 0 else INDEX_LAYERS[i + 1] for i, wl in zip(bands, wls)]
    names = [name for name, _ in layers]
    offsets = [offset for _, offset in layers]
    # 记录未完成的列布局变更，防止中断后混用不同波段的逐景文件。
    pending = cache_dir / 'band_layout_pending.json'
    fresh = fresh or pending.exists()
    # 波段或波段平均方式与已有观测表不同：全部场景重新计算
    if not fresh:
        for s_ in scales:
            mp = observation_dir(cfg, s_) / 'observations_meta.json'
            if not mp.exists() and any(mp.parent.glob('scene_*.npz')):
                fresh = True
                break
            if mp.exists():
                old_meta = load_json(mp)
                if (old_meta.get('bands_0based') != bands or old_meta.get('band_names') != names
                        or old_meta.get('band_offsets_after_scale', [0.0] * len(bands)) != offsets
                        or (old_meta.get('band_groups_0based') or [[b_] for b_ in old_meta.get('bands_0based', [])]) != band_groups):
                    fresh = True
                    log('波段或波段平均方式有变化：全部场景重新计算')
                    break
    if fresh:
        save_json({'bands_0based': bands, 'band_names': names}, pending)
    log(f'参与场景 {len(use)} 景' + (f'；配准误差超限剔除 {screened}' if screened else '')
        + f'；波段 {names}；尺度 {scales} m（基础尺度 {oc["support_m"]} m）')

    tasks = []
    for sid, cam, w_reg in use:
        out_paths = {scale_key(s_): str(observation_dir(cfg, s_) / f'scene_{sid}.npz') for s_ in scales}
        if all(Path(x).exists() for x in out_paths.values()) and not fresh:
            continue
        s = sj['scenes'][sid]
        data_info = {k_: s[k_] for k_ in ('data_path', 'samples', 'lines', 'bands', 'data_type', 'byte_order',
                                           'header_offset', 'interleave')}
        if not Path(str(data_info['data_path'])).exists():
            alt = Path(str(cfg['paths']['ref_root'])) / Path(str(data_info['data_path']).replace('\\', '/')).name
            data_info['data_path'] = str(alt)
        intr = reg.CameraIntrinsics.from_camera_model(dict(cam['camera_model']))
        fp = cam.get('displacement_field')
        field_path = str(reg_dir / fp) if (fp and bool(oc['use_local_fields']) and (reg_dir / fp).exists()) else None
        tasks.append({'scene_id': sid, 'intr': dict(intr.__dict__), 'R': cam['world_to_camera_R'],
                      'C': (np.asarray(cam['camera_xyz']) - origin).tolist(), 'w_reg': w_reg, 'field_path': field_path,
                      'info': data_info, 'scale': s.get('reflectance_scale_factor', 1.0), 'bands': bands,
                      'band_groups': band_groups, 'band_offsets': offsets,
                      'scales': scales, 'sun_group': int(info['sun_groups'][sid]), 'sun_dir': s['sun_dir_xyz'],
                      'out_paths': out_paths})
    log(f'待处理 {len(tasks)} 景（已完成 {len(use) - len(tasks)} 景）')
    stats_path = cache_dir / 'scene_stats.json'
    stats = load_json(stats_path) if stats_path.exists() and not fresh else {}

    def report(r):
        stats[r['scene_id']] = r
        sc = r.get('scales', {})
        msg = '  '.join(f'{k} m：{v["n_units"]} 单元/清晰 {v["frac_clear"]:.0%}' for k, v in sc.items())
        log(f'{r["scene_id"]}：可见点 {r["n_points_visible"]}；{msg}；{r["seconds"]:.1f}s')
        save_json(stats, stats_path)

    if tasks:
        nw = max(1, min(int(oc['workers']), len(tasks)))
        if nw > 1:
            with ProcessPoolExecutor(max_workers=nw, initializer=_worker_init, initargs=(str(cache_dir), oc, scales)) as ex:
                for r in ex.map(_task_scene, tasks):
                    report(r)
        else:
            _worker_init(str(cache_dir), oc, scales)
            for t in tasks:
                report(_task_scene(t))
    for s_ in scales:
        key = scale_key(s_)
        od = observation_dir(cfg, s_)
        meta = {'scenes': [sid for sid, _, _ in use], 'scenes_screened_out': screened,
                'bands_0based': bands, 'wavelengths_nm': wls, 'band_names': names,
                'band_offsets_after_scale': offsets,
                'band_groups_0based': band_groups,
                'support_m': float(s_), 'base_support_m': float(oc['support_m']), 'scales_m': scales,
                'windows_m': windows_for_scale(oc, float(s_)), 'origin_xyz': origin.tolist(),
                'solar': {sid: {'sun_dir_xyz': sj['scenes'][sid]['sun_dir_xyz'],
                                'solar_zenith_deg': sj['scenes'][sid]['solar_zenith_deg'],
                                'solar_azimuth_grid_deg': sj['scenes'][sid].get('solar_azimuth_grid_deg'),
                                'datetime_local': sj['scenes'][sid].get('datetime_local_iso'),
                                'camera_xyz': cams['scenes'][sid]['camera_xyz'],
                                'registration_weight': w_reg} for sid, _, w_reg in use},
                'scene_stats': {sid: (stats.get(sid, {}).get('scales', {}) or {}).get(key) for sid, _, _ in use},
                'prepare': {**{k_: v_ for k_, v_ in info.items() if k_ != 'scales'}, **info['scales'][key]},
                'config': oc, 'quantity': 'footprint-averaged apparent directional reflectance factor (DRF) for physical bands and footprint-averaged native indices for appended bands',
                'runtime_s': float(time.time() - t_start)}
        save_json(meta, od / 'observations_meta.json')
        n_obs = sum(int(((stats.get(sid_, {}).get('scales', {}) or {}).get(key) or {}).get('n_units', 0)) for sid_ in meta['scenes'])
        log(f'尺度 {key} m：{len(meta["scenes"])} 景，单元观测 {n_obs} 条 → {od}')
    log(f'完成（{time.time() - t_start:.0f}s）')

    pending.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
