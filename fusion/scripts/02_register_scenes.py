# -*- coding: utf-8 -*-
"""
02_register_scenes.py —— 无控制点、无人工标注的 LiDAR 驱动自动配准（hpf_v1 融合第 2 步，算法同 hpf_v4）
=================================================================================

输入：01_scenes/scenes.json（GNSS 位置 + BRDF 观测方向构成的初始位姿）、配准点云
      （paths.registration_pointcloud_ply，应覆盖影像视场）、各景 REF 立方体的近红外波段。

流程（算法细节见 opf_hsi/registration.py 文件头）：
  1. 初值多假设检验：GNSS/BRDF 位姿及其粗搜索候选（扩大视场的旋转 + 平移模板搜索）逐一精化，按 NCC 择优；
  2. 结构配准：按每景太阳方向渲染“阴影 + 法向”合成亮度图，与真实 NIR 分块 NCC 匹配 → 稳健后方交会；
  3. 联合平差：全部场景共享焦距/径向畸变，估计 GNSS 与点云坐标系之间的平移 b 与水平旋转 θ，及逐景 δ_k；
  4. 纹理自举：多视角中位数“点云纹理”渲染回各景再匹配 + 联合平差；结构阶段失败的场景用纹理重试；
  5. 精度评估：内点残差、空间分块交叉验证留出残差、配准前后多视角一致性；
  6. 局部位移场：刚性模型之外的平滑残差位移（树冠晃动等），供 03 步取值时使用；
  7. 独立检验：相邻两景经点云表面互相重采样后的同名点相对误差（不依赖点云纹理）；
  8. 输出 02_registration/：cameras.json（每景最终相机）、fields/*.npz（局部位移场）、registration_report.csv、
     registration_summary.json、qc/*.jpg（配准前 / 刚性配准后 / 加位移场后；青=真实影像，红=点云纹理，对齐处为灰色）。

hpf_v1：配准结果可直接导入（registration.import_from 或 --import-from）。适用于影像与点云坐标系都没有变化、
只是换了待融合点云范围的情况：本工程的 1ha.las / 1ha_s.las 与 hpf_v4 配准所用 point.ply 是同一套 LiDAR 数据
（重叠区 99.85% 的点坐标差 < 1 mm），61 景影像也相同，因此可直接导入 hpf_v4 的 02_registration，
不必重算（重算约 12 分钟，结果在 0.1 px 量级内一致）。导入时校验场景是否齐全，并写 import_info.json。
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from opf_hsi import progress
from opf_hsi.common import ensure_dir, load_config, load_json, save_json, start_log, write_csv
from opf_hsi.envi import EnviCube, bilinear_sample
from opf_hsi import registration as reg


# =============================================================================
# 默认参数（project_config.yaml 的 registration 段可覆盖任一项）
# 尺度 scale 相对全分辨率（1886 px）；patch/step/search 以该尺度下的像素计；*_px 阈值为全分辨率像素。
# =============================================================================
DEFAULT_REG_CFG: dict = {
    'workers': 6,
    'voxel_size_m': 0.08,
    'normal_k': 16,
    'exclude_regions': [],            # [{center_xy: [x, y], radius_m: r}]：不参与匹配的区域（如泛光的塔）
    'image_wavelength_range_nm': [760.0, 900.0],
    'image_band_numbers': [],
    'image_max_bands': 12,
    'exclude_band_numbers': [165, 166, 167, 168],
    'lcn_sigma_full_px': 16.0,
    'splat_px': 1,
    'min_inliers': 30,
    'max_final_rmse_px': 8.0,
    'cross_validation_folds': 5,
    'write_qc': True,
    'qc_scale': 0.35,
    'shading': {'shadow_grid_m': 0.10, 'canopy_light_depth_m': 0.5, 'lambert_weight': 0.5, 'ambient': 0.08,
                'sun_group_deg': 0.5,
                'fallback_sun': 'zenith'},    # 无 GPS 时间（无太阳方向）时：zenith=按正上方光照渲染冠层遮蔽，none=只用法向
    'coarse_search': {'enabled': True, 'scale': 0.125, 'pad_fraction': 0.5, 'roll_range_deg': 10.0,
                      'near_nadir_zenith_deg': 25.0, 'near_nadir_roll_range_deg': 45.0,
                      'full_circle_zenith_deg': 10.0, 'full_circle_roll_step_deg': 2.0,
                      'roll_step_deg': 1.0, 'crop_fraction': 0.8, 'top_k': 3},
    'quality': {'min_ncc_abs': 0.05, 'min_ncc_rel': 0.35, 'min_inlier_rel': 0.3},
    'structure_levels': [
        {'scale': 0.25, 'patch': 40, 'step': 20, 'search': 24, 'iterations': 2, 'solve_position': True,
         'ncc_min': 0.20, 'margin_min': 0.03, 'gross_px': 80.0, 'inlier_px': 12.0},
        {'scale': 0.5, 'patch': 56, 'step': 28, 'search': 12, 'iterations': 2, 'solve_position': True,
         'ncc_min': 0.25, 'margin_min': 0.03, 'gross_px': 30.0, 'inlier_px': 6.0},
    ],
    'texture_stage': {'enabled': True, 'iterations': 2, 'scale': 0.5, 'patch': 48, 'step': 24, 'search': 8,
                      'ncc_min': 0.35, 'margin_min': 0.03, 'gross_px': 16.0, 'inlier_px': 4.0, 'min_views': 3,
                      'pixel_stride': 1, 'border_px': 8, 'structure_weight': 0.3},
    'priors': {'position_sigma_m': [3.0, 3.0, 5.0], 'loose_position_sigma_m': [10.0, 10.0, 25.0],
               'common_offset_sigma_m': [20.0, 20.0, 50.0], 'gnss_rotation_sigma_deg': 10.0,
               'focal_sigma_rel': 0.05, 'k1_sigma': 0.1, 'k2_sigma': 0.1, 'principal_point_sigma_px': 30.0,
               'rotation_sigma_deg': None, 'pixel_sigma_px': 1.0},
    'joint': {'estimate_focal': True, 'estimate_k1': True, 'estimate_k2': False, 'estimate_principal_point': False,
              'estimate_common_offset': True, 'estimate_gnss_rotation': True, 'max_nfev': 60},
    # 同名点三维坐标取模板中心视线 × z-buffer 深度（精确反投影），消除离散点的像元量化误差
    'exact_match_geometry': True,
    # 局部形变场：刚性相机模型之外的平滑残差位移（树冠晃动、LiDAR 与影像采集时刻差异等），03 取值时加上
    'local_fields': {'enabled': True, 'iterations': 2, 'scale': 0.5, 'patch': 32, 'step': 8, 'search': 6,
                     'ncc_min': 0.3, 'margin_min': 0.02, 'max_abs_px': 8.0, 'sigma_px': 24.0, 'grid_px': 16,
                     'shrink': 0.1, 'robust_px': 3.0, 'holdout_block_px': 96},
    # 独立检验：相邻两景经点云表面互相重采样后做同名点匹配（不依赖点云纹理），给出相对配准误差
    'pairwise_check': {'enabled': True, 'neighbours': 1, 'grid_step_px': 48, 'patch_px': 48, 'search_px': 5,
                       'ncc_min': 0.5},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def log(msg: str) -> None:
    print(f'[02 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# =============================================================================
# 场景与影像
# =============================================================================
def _as_float_list(v) -> list[float]:
    return [float(x) for x in (v or [])]


def select_band_numbers(meta: dict, bands: int, rc: dict) -> list[int]:
    explicit = [int(b) for b in (rc.get('image_band_numbers') or [])]
    if explicit:
        return [b for b in explicit if 1 <= b <= bands]
    excl = {int(b) for b in (rc.get('exclude_band_numbers') or [])}
    wl = _as_float_list(meta.get('wavelengths', []))
    finite_wl = [w for w in wl if np.isfinite(w)]
    if finite_wl and max(finite_wl) < 10.0:  # 以微米记录的波长
        wl = [w * 1000.0 for w in wl]
    lo, hi = [float(x) for x in rc.get('image_wavelength_range_nm', [760.0, 900.0])]
    chosen = [i + 1 for i, w in enumerate(wl[:bands]) if np.isfinite(w) and lo <= w <= hi and (i + 1) not in excl]
    if not chosen:
        # 无波长信息：退回到靠后 1/3 波段（近红外）
        start = max(1, int(bands * 0.6))
        chosen = [b for b in range(start, min(bands, start + 10) + 1) if b not in excl]
    max_b = int(rc.get('image_max_bands', 12) or 0)
    if max_b > 0 and len(chosen) > max_b:
        # 均匀抽取若干波段求平均即可（信噪比已足够），减少读盘量
        idx = np.unique(np.round(np.linspace(0, len(chosen) - 1, max_b)).astype(int))
        chosen = [chosen[i] for i in idx]
    return chosen


def load_registration_band(info: dict) -> tuple[np.ndarray, np.ndarray]:
    """配准波段（近红外若干波段）的平均影像及有效掩膜。"""
    cube = EnviCube(info)
    acc = None
    for b in info['band_numbers']:
        plane = cube.read_band(int(b) - 1)
        acc = plane if acc is None else acc + plane
    cube.close()
    img = acc / float(max(1, len(info['band_numbers'])))
    valid = np.isfinite(img) & (img > 0)
    return img.astype(np.float32), valid


# =============================================================================
# 工作进程
# =============================================================================
_W: dict = {}


def _worker_init(cache_dir: str, img_cache_dir: str, rc: dict, scene_static: dict) -> None:
    import warnings
    warnings.filterwarnings('ignore')
    cd = Path(cache_dir)
    _W['points'] = np.load(cd / 'reg_points_local.npy').astype(np.float64)
    _W['point_mask'] = np.load(cd / 'reg_point_mask.npy')
    _W['cache_dir'] = cd
    _W['img_cache'] = Path(img_cache_dir)
    _W['rc'] = rc
    _W['scenes'] = scene_static
    _W['shade'] = {}
    _W['texture'] = {}
    _W['band_full'] = {}


def _get_real(sid: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    f = _W['img_cache'] / f'{sid}_s{int(round(scale * 10000)):05d}.npz'
    if f.exists():
        try:
            with np.load(f) as z:  # 及时关闭文件句柄（Windows 下未关闭的文件无法被替换）
                return z['img'].astype(np.float32), z['valid'].astype(bool)
        except Exception:
            pass
    if sid not in _W['band_full']:
        _W['band_full'].clear()
        _W['band_full'][sid] = load_registration_band(_W['scenes'][sid])
    full, fvalid = _W['band_full'][sid]
    # 一次读盘生成本次运行用到的全部尺度，避免同一景在不同进程中重复读取 ENVI
    out = None
    for sc_ in sorted(set([float(scale)] + [float(x) for x in _W['rc'].get('_all_scales', [])])):
        f_ = _W['img_cache'] / f'{sid}_s{int(round(sc_ * 10000)):05d}.npz'
        if f_.exists() and abs(sc_ - float(scale)) > 1e-9:
            continue
        img_, valid_ = reg.prepare_real_image(full, fvalid, sc_)
        tmp = f_.with_name(f_.stem + f'.{os.getpid()}.tmp.npz')
        np.savez(tmp, img=img_, valid=valid_)
        os.replace(tmp, f_)
        if abs(sc_ - float(scale)) <= 1e-9:
            out = (img_, valid_)
    return out


def _structure_attr(sid: str) -> np.ndarray:
    g = int(_W['scenes'][sid]['sun_group'])
    if g not in _W['shade']:
        _W['shade'].clear()
        _W['shade'][g] = np.load(_W['cache_dir'] / f'shade_g{g:03d}.npy').astype(np.float32)
    return _W['shade'][g]


def _texture_attr(path: str) -> np.ndarray:
    if path not in _W['texture']:
        _W['texture'].clear()
        _W['texture'][path] = np.load(path).astype(np.float32)
    return _W['texture'][path]


def _lcn_sigma(scale: float) -> float:
    return max(1.2, float(_W['rc']['lcn_sigma_full_px']) * float(scale))


def _render_attr(R, C, intr_s, attr):
    rr = reg.render_points(_W['points'], R, C, intr_s, attrs={'a': attr}, splat_px=int(_W['rc']['splat_px']))
    img = rr.images['a']
    return rr, img, np.isfinite(img)


def _attr_for(sid: str, mode: str, texture_path: str | None) -> np.ndarray:
    attr = _structure_attr(sid) if mode == 'structure' else _texture_attr(texture_path)
    return np.where(_W['point_mask'], attr, np.nan).astype(np.float32)


def _priors(position_sigma_m) -> reg.PosePriors:
    pri = _W['rc']['priors']
    return reg.PosePriors(position_sigma_m=np.asarray(position_sigma_m, dtype=np.float64),
                          rotation_sigma_deg=pri.get('rotation_sigma_deg'),
                          pixel_sigma_px=float(pri.get('pixel_sigma_px', 1.0)))


def _level_core(sid: str, R: np.ndarray, C: np.ndarray, C_prior: np.ndarray, intr: reg.CameraIntrinsics,
                lv: dict, attr: np.ndarray, priors: reg.PosePriors, measure_after: bool = True) -> dict:
    """一景在一个层级上的“渲染→匹配→稳健解算”迭代。"""
    rc = _W['rc']
    s = float(lv['scale'])
    intr_s = intr.scaled(s)
    sx = intr_s.width / float(intr.width)
    sy = intr_s.height / float(intr.height)
    real, real_valid = _get_real(sid, s)
    sigma = _lcn_sigma(s)
    real_lcn, real_ok = reg.local_contrast_normalize(real, real_valid, sigma)
    ncc_min = float(lv['ncc_min'])
    min_inl = int(rc['min_inliers'])
    hist = []
    last = None
    ncc_before = ncc_after = float('nan')
    status = 'ok'
    for it in range(int(lv['iterations'])):
        rr, synth, sv = _render_attr(R, C, intr_s, attr)
        s_lcn, s_ok = reg.local_contrast_normalize(synth, sv, sigma)
        g = reg.global_ncc(s_lcn, s_ok, real_lcn, real_ok)
        if it == 0:
            ncc_before = g
        exact = bool(rc.get('exact_match_geometry', True))
        ms = reg.match_patches_auto(
            s_lcn, s_ok, real_lcn, real_ok, rr.index, _W['points'], patch=int(lv['patch']), step=int(lv['step']),
            search=int(lv['search']), ncc_min=ncc_min, margin_min=float(lv.get('margin_min', 0.03)),
            depth_img=rr.depth if exact else None, camera=(R, C, intr_s) if exact else None,
            edge_depth_m=lv.get('edge_depth_m'),
        )
        if len(ms) < min_inl:
            status = 'too_few_matches'
            hist.append({'it': it, 'n_matches': len(ms), 'status': status, 'ncc_global': g})
            break
        uv_full = reg.working_to_full(ms.real_xy, sx, sy)
        w = np.clip((ms.ncc - ncc_min) / max(1e-6, 1.0 - ncc_min), 0.05, 1.0)
        res = reg.robust_pose_with_outliers(
            ms.xyz, uv_full, w, R, C, C_prior, intr, priors, gross_px=float(lv['gross_px']),
            final_min_px=float(lv['inlier_px']), fix_position=not bool(lv.get('solve_position', True)),
            min_inliers=min_inl,
        )
        if (not res['success']) or res['n_inliers'] < min_inl:
            status = 'solve_failed'
            hist.append({'it': it, 'n_matches': len(ms), 'n_inliers': res['n_inliers'], 'status': status, 'ncc_global': g})
            break
        dR = reg.rotation_angle_deg(res['R'], R)
        dC = float(np.linalg.norm(res['C'] - C))
        R, C = res['R'], res['C']
        last = (ms, uv_full, w, res['inliers'], res)
        hist.append({'it': it, 'n_matches': len(ms), 'n_inliers': res['n_inliers'], 'rmse_px': res['rmse_px'],
                     'median_px': res['median_px'], 'd_rot_deg': dR, 'd_pos_m': dC, 'ncc_global': g, 'status': 'ok'})
        if dR < 0.003 and dC < 0.03:
            break
    if last is not None and measure_after:
        _, synth, sv = _render_attr(R, C, intr_s, attr)
        s_lcn, s_ok = reg.local_contrast_normalize(synth, sv, sigma)
        ncc_after = reg.global_ncc(s_lcn, s_ok, real_lcn, real_ok)
    out = {'scene_id': sid, 'R': np.asarray(R).tolist(), 'C': np.asarray(C).tolist(), 'history': hist,
           'status': status if last is None else 'ok', 'ncc_before': ncc_before, 'ncc_after': ncc_after,
           'matches': None}
    if last is not None:
        ms, uv_full, w, inl, res = last
        out['matches'] = {'uv': uv_full[inl], 'X': ms.xyz[inl], 'w': w[inl], 'ncc': ms.ncc[inl],
                          'n_raw': int(len(ms)), 'n_inliers': int(inl.sum()), 'rmse_px': res['rmse_px'],
                          'median_px': res['median_px']}
    return out


def _task_level(p: dict) -> dict:
    sid = p['scene_id']
    intr = reg.CameraIntrinsics(**p['intr'])
    attr = _attr_for(sid, p['mode'], p.get('texture_path'))
    levels = p['levels'] if 'levels' in p else [p['level']]
    R = np.asarray(p['R'], dtype=np.float64)
    C = np.asarray(p['C'], dtype=np.float64)
    out = None
    for i, lv in enumerate(levels):
        out = _level_core(sid, R, C, np.asarray(p['C_prior'], dtype=np.float64), intr, lv, attr,
                          _priors(p['position_sigma_m'] if 'position_sigmas' not in p else p['position_sigmas'][i]),
                          measure_after=bool(p.get('measure_after', True)) or i < len(levels) - 1)
        if out['matches'] is None:
            break
        R = np.asarray(out['R'], dtype=np.float64)
        C = np.asarray(out['C'], dtype=np.float64)
    return out


def _task_init(p: dict) -> dict:
    """
    初值多假设检验：候选 = GNSS/BRDF 初始位姿（重试时加上当前位姿）以及它们各自的粗搜索结果
    （扩大视场画布上的旋转 + 平移模板搜索）；每个候选用第一层配准参数快速精化（旋转 + 位置），
    以精化后的全局 NCC 选优。正确的候选会收敛到同一解，错误候选不收敛或 NCC≈0。
    近天底景的方位角几乎不约束 roll，粗搜索会做全周 roll 搜索。
    """
    sid = p['scene_id']
    rc = _W['rc']
    cs = rc['coarse_search']
    intr = reg.CameraIntrinsics(**p['intr'])
    C = np.asarray(p['C'], dtype=np.float64)
    attr = _attr_for(sid, p['mode'], p.get('texture_path'))
    C_prior = np.asarray(p.get('C_prior', p['C']), dtype=np.float64)
    pos_sig = p.get('position_sigma_m', rc['priors']['loose_position_sigma_m'])
    lv = dict(p['level'])
    lv['iterations'] = int(p.get('quick_iterations', 2))
    # 同时解位置（宽松先验）：GNSS 高程基准差会造成随深度变化的视差，只解旋转时
    # 正确假设也难以收敛到像素级，全局 NCC 无法区分真伪。
    lv['solve_position'] = True
    hyps: list[tuple[str, np.ndarray]] = [(n, np.asarray(R, dtype=np.float64)) for n, R in p['hypotheses']]
    diag = []
    if bool(cs.get('enabled', True)):
        real_s, valid_s = _get_real(sid, float(cs['scale']))
        zen = float(p.get('view_zenith_deg', 90.0))
        step = float(cs['roll_step_deg'])
        if zen < float(cs.get('full_circle_zenith_deg', 10.0)):
            # 正射附近：BRDF 方位角对影像朝向几乎没有约束，roll 全周搜索
            rr, step = 180.0, max(step, float(cs.get('full_circle_roll_step_deg', 2.0)))
        elif zen < float(cs['near_nadir_zenith_deg']):
            rr = float(cs['near_nadir_roll_range_deg'])
        else:
            rr = float(cs['roll_range_deg'])
        for name, R0 in list(hyps):
            res = reg.coarse_global_search(
                _W['points'], attr, R0, C, intr, real_s, valid_s, scale=float(cs['scale']),
                pad_fraction=float(cs['pad_fraction']), roll_range_deg=rr, roll_step_deg=step,
                lcn_sigma=_lcn_sigma(float(cs['scale'])), crop_fraction=float(cs['crop_fraction']),
                splat_px=int(rc['splat_px']), top_k=int(cs.get('top_k', 3)),
            )
            for ci, cand in enumerate(res['candidates']):
                d = {'hypothesis': f'{name}+coarse{ci + 1}', 'coarse_identity': res['identity_score'],
                     'coarse_score': cand['score'], 'coarse_roll_deg': cand['roll_deg']}
                pr = reg.PosePriors(position_sigma_m=np.array([1e3, 1e3, 1e3]))
                sol = reg.robust_pose_with_outliers(
                    cand['xyz'], cand['uv_full'], np.ones(cand['uv_full'].shape[0]), R0, C, C, intr, pr,
                    gross_px=4.0 / float(cs['scale']), final_min_px=2.0 / float(cs['scale']), fix_position=True,
                    min_inliers=12,
                )
                if sol['success']:
                    rot_change = reg.rotation_angle_deg(sol['R'], R0)
                    d['coarse_rotation_change_deg'] = rot_change
                    if rot_change > 0.05:  # 与原假设几乎相同则不重复验证
                        hyps.append((d['hypothesis'], np.asarray(sol['R'])))
                diag.append(d)
    best = None
    for name, R0 in hyps:
        out = _level_core(sid, R0, C, C_prior, intr, lv, attr, _priors(pos_sig), measure_after=True)
        ok = out['matches'] is not None
        n_in = out['matches']['n_inliers'] if ok else 0
        score = out['ncc_after'] if (ok and np.isfinite(out['ncc_after'])) else -1.0
        diag.append({'hypothesis': name, 'quick_ncc_after': out['ncc_after'], 'quick_n_inliers': n_in,
                     'quick_ncc_before': out['ncc_before']})
        key = (score, n_in)
        if best is None or key > best[0]:
            best = (key, name, np.asarray(out['R'] if ok else R0, dtype=np.float64),
                    np.asarray(out['C'] if ok else C, dtype=np.float64))
    return {'scene_id': sid, 'chosen': best[1], 'R': best[2].tolist(), 'C': best[3].tolist(),
            'score': best[0][0], 'n_inliers': best[0][1], 'diagnostics': diag}


def _load_field(path: str | None):
    """读取局部位移场 (fx, fy, grid_px)，工作进程内缓存。"""
    if not path:
        return None
    cache = _W.setdefault('fields', {})
    if path not in cache:
        if len(cache) > 8:
            cache.clear()
        with np.load(path) as z:
            cache[path] = (z['fx'].astype(np.float32), z['fy'].astype(np.float32), int(z['grid_px']))
    return cache[path]


def _task_sample(p: dict) -> dict:
    """把一景的配准波段值采样到可见点（z-buffer），用于多视角纹理；有局部位移场时在 投影+D 处取值。"""
    sid = p['scene_id']
    intr = reg.CameraIntrinsics(**p['intr'])
    s = float(p['scale'])
    intr_s = intr.scaled(s)
    R = np.asarray(p['R'], dtype=np.float64)
    C = np.asarray(p['C'], dtype=np.float64)
    rr = reg.render_points(_W['points'], R, C, intr_s, attrs=None, splat_px=0)
    real, rv = _get_real(sid, s)
    H, W = rr.index.shape
    b = int(p.get('border_px', 8))
    m = (rr.index >= 0) & rv
    m[:b, :] = False
    m[-b:, :] = False
    m[:, :b] = False
    m[:, -b:] = False
    stride = int(p.get('stride', 1))
    if stride > 1:
        sub = np.zeros_like(m)
        sub[::stride, ::stride] = True
        m &= sub
    F = _load_field(p.get('field_path'))
    if F is None:
        ids = rr.index[m].astype(np.int64)
        vals = real[m].astype(np.float64)
    else:
        ys, xs = np.nonzero(m)
        ids = rr.index[ys, xs].astype(np.int64)
        sx = intr_s.width / float(intr.width)
        full = np.column_stack([(xs + 0.5) / sx - 0.5, (ys + 0.5) / sx - 0.5])
        d = reg.sample_displacement_field(F[0], F[1], full, F[2]) * sx
        vals = bilinear_sample(np.where(rv, real, np.nan).astype(np.float32), xs + d[:, 0], ys + d[:, 1]).astype(np.float64)
    keep = _W['point_mask'][ids] & np.isfinite(vals) & (vals > 0)
    ids, vals = ids[keep], vals[keep]
    if ids.size == 0:
        return {'scene_id': sid, 'ids': np.zeros(0, np.int32), 'vals': np.zeros(0, np.float32)}
    vals = vals / float(np.median(vals))
    u, inv = np.unique(ids, return_inverse=True)
    inv = inv.reshape(-1)
    v = np.bincount(inv, weights=vals) / np.bincount(inv)
    return {'scene_id': sid, 'ids': u.astype(np.int32), 'vals': v.astype(np.float32)}


def _task_field(p: dict) -> dict:
    """
    一景的局部位移场：以最终相机渲染点云纹理，密集匹配（精确反投影几何），残差 = 真实像点 − 刚性投影；
    平滑成位移场并保存。棋盘格分块留出检验（一半匹配拟合、另一半评估）给出位移场的预测精度。
    """
    sid = p['scene_id']
    lf = p['lf']
    intr = reg.CameraIntrinsics(**p['intr'])
    R = np.asarray(p['R'], dtype=np.float64)
    C = np.asarray(p['C'], dtype=np.float64)
    s = float(lf['scale'])
    intr_s = intr.scaled(s)
    attr = _attr_for(sid, 'texture', p['texture_path'])
    rr, synth, sv = _render_attr(R, C, intr_s, attr)
    real, rv = _get_real(sid, s)
    sig = _lcn_sigma(s)
    s_lcn, s_ok = reg.local_contrast_normalize(synth, sv, sig)
    r_lcn, r_ok = reg.local_contrast_normalize(real, rv, sig)
    ms = reg.match_patches_auto(s_lcn, s_ok, r_lcn, r_ok, rr.index, _W['points'], patch=int(lf['patch']),
                           step=int(lf['step']), search=int(lf['search']), ncc_min=float(lf['ncc_min']),
                           margin_min=float(lf.get('margin_min', 0.02)), depth_img=rr.depth, camera=(R, C, intr_s))
    out = {'scene_id': sid, 'ok': False, 'n_matches': int(len(ms))}
    if len(ms) < 50:
        return out
    sx = intr_s.width / float(intr.width)
    uv_obs = reg.working_to_full(ms.real_xy, sx, sx)
    u, v, _ = reg.project_points(ms.xyz, R, C, intr)
    uvp = np.column_stack([u, v])
    res = uv_obs - uvp
    mag = np.hypot(res[:, 0], res[:, 1])
    keep = np.isfinite(mag) & (mag <= float(lf['max_abs_px']))
    w = np.clip((ms.ncc - float(lf['ncc_min'])) / max(1e-6, 1.0 - float(lf['ncc_min'])), 0.05, 1.0)
    kw = dict(width=intr.width, height=intr.height, grid_px=int(lf['grid_px']), shrink=float(lf['shrink']),
              robust_px=float(lf['robust_px']))
    fx, fy, sup = reg.smooth_displacement_field(uvp[keep], res[keep], w[keep], float(lf['sigma_px']), **kw)
    # 留出检验
    B = float(lf.get('holdout_block_px', 96))
    blk = ((np.floor(uvp[:, 0] / B) + np.floor(uvp[:, 1] / B)) % 2 == 0)
    errs = []
    for a in (blk, ~blk):
        tr, te = keep & a, keep & ~a
        if int(tr.sum()) < 20 or int(te.sum()) < 20:
            continue
        fx_a, fy_a, _ = reg.smooth_displacement_field(uvp[tr], res[tr], w[tr], float(lf['sigma_px']), **kw)
        errs.append(res[te] - reg.sample_displacement_field(fx_a, fy_a, uvp[te], int(lf['grid_px'])))
    e = np.vstack(errs) if errs else np.zeros((0, 2))
    em = np.hypot(e[:, 0], e[:, 1]) if e.size else np.zeros(0)
    rm = mag[keep]
    dfield = reg.sample_displacement_field(fx, fy, uvp[keep], int(lf['grid_px']))
    Path(p['out_path']).parent.mkdir(parents=True, exist_ok=True)
    np.savez(p['out_path'], fx=fx, fy=fy, support=sup, grid_px=int(lf['grid_px']), sigma_px=float(lf['sigma_px']),
             width=int(intr.width), height=int(intr.height))
    out.update({'ok': True, 'path': p['out_path'], 'n_used': int(keep.sum()),
                'rigid_median_px': float(np.median(rm)), 'rigid_p90_px': float(np.percentile(rm, 90)),
                'holdout_median_px': float(np.median(em)) if em.size else float('nan'),
                'holdout_p90_px': float(np.percentile(em, 90)) if em.size else float('nan'),
                'field_rms_px': float(np.sqrt(np.mean((dfield ** 2).sum(axis=1)))),
                'field_max_px': float(np.max(np.hypot(dfield[:, 0], dfield[:, 1])))})
    return out


def _task_pair(p: dict) -> dict:
    """独立检验：相邻两景经点云表面互相重采样后的同名点位移（刚性 / 加局部位移场）。"""
    si, sj = p['scene_i'], p['scene_j']
    pc = p['pc']
    cams_ = {}
    depth = {}
    for sid, cam in ((si, p['cam_i']), (sj, p['cam_j'])):
        intr = reg.CameraIntrinsics(**cam['intr'])
        R = np.asarray(cam['R'], dtype=np.float64)
        C = np.asarray(cam['C'], dtype=np.float64)
        cams_[sid] = (R, C, intr)
        depth[sid] = reg.render_points(_W['points'], R, C, intr, attrs=None, splat_px=2).depth
    img_i, val_i = _get_real(si, 1.0)
    img_j, val_j = _get_real(sj, 1.0)
    out = {'scene_i': si, 'scene_j': sj}
    variants = [('rigid', None, None)]
    Fi, Fj = _load_field(p.get('field_i')), _load_field(p.get('field_j'))
    if Fi is not None and Fj is not None:
        variants.append(('field', Fi, Fj))
    for tag, fi, fj in variants:
        wj, wv = reg.warp_to_view(img_j, val_j, depth[si], depth[sj], cams_[si], cams_[sj], fi, fj)
        a = reg.pairwise_misalignment(img_i, val_i, wj, wv, depth[si], grid_step=int(pc['grid_step_px']),
                                      patch=int(pc['patch_px']), search=int(pc['search_px']),
                                      ncc_min=float(pc['ncc_min']))
        if a.shape[0] < 20:
            out[f'{tag}_n'] = int(a.shape[0])
            continue
        d = a[:, 2:4]
        m = np.median(d, axis=0)
        out.update({f'{tag}_n': int(a.shape[0]), f'{tag}_median_px': float(np.median(np.hypot(d[:, 0], d[:, 1]))),
                    f'{tag}_systematic_px': float(np.hypot(m[0], m[1])),
                    f'{tag}_p90_px': float(np.percentile(np.hypot(d[:, 0], d[:, 1]), 90))})
    return out


def _task_qc(p: dict) -> dict:
    """
    质检图（JPEG）：左=配准前（GNSS/BRDF 位姿），中=刚性配准后，右=刚性 + 局部位移场（若有）。
    真实影像显示为青色，点云纹理渲染为红色，两者对齐时叠加为灰色，错位处出现红/青色边缘。
    """
    import cv2
    sid = p['scene_id']
    s = float(p['scale'])
    real, rv = _get_real(sid, s)
    attr = _texture_attr(p['texture_path']) if p.get('texture_path') else _structure_attr(sid)
    sigma = _lcn_sigma(s)
    keys = ['before', 'after'] + (['field'] if p.get('field_path') else [])
    panels, nccs = [], []
    for key in keys:
        pose = 'after' if key == 'field' else key
        intr_full = reg.CameraIntrinsics(**p[f'intr_{pose}'])
        intr = intr_full.scaled(s)
        img, val = real, rv
        if key == 'field':  # 把真实影像按位移场“拉回”刚性投影位置：real(p + D(p))
            F = _load_field(p['field_path'])
            H, W = real.shape
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            sx = intr.width / float(intr_full.width)
            full = np.column_stack([((xx + 0.5) / sx - 0.5).ravel(), ((yy + 0.5) / sx - 0.5).ravel()])
            d = reg.sample_displacement_field(F[0], F[1], full, F[2]) * sx
            mx = (xx.ravel() + d[:, 0]).reshape(H, W).astype(np.float32)
            my = (yy.ravel() + d[:, 1]).reshape(H, W).astype(np.float32)
            img = cv2.remap(np.where(rv, real, 0).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
            val = cv2.remap(rv.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0.5
        r_lcn, r_ok = reg.local_contrast_normalize(img, val, sigma)
        g_real = reg.to_uint8(cv2.GaussianBlur(np.where(val, img, 0).astype(np.float32), (0, 0), 1.0), val)
        _, synth, sv = _render_attr(np.asarray(p[f'R_{pose}']), np.asarray(p[f'C_{pose}']), intr, attr)
        s_lcn, s_ok = reg.local_contrast_normalize(synth, sv, sigma)
        nccs.append(reg.global_ncc(s_lcn, s_ok, r_lcn, r_ok))
        fill = float(np.nanmedian(synth[sv])) if np.any(sv) else 0.0
        g_syn = reg.to_uint8(cv2.GaussianBlur(np.where(sv, synth, fill).astype(np.float32), (0, 0), 1.0), sv)
        bgr = np.dstack([g_real, g_real, g_syn])
        bgr[~sv] = np.dstack([g_real, g_real, g_real])[~sv] // 2
        label = {'before': 'BEFORE', 'after': 'AFTER (rigid)', 'field': 'AFTER + local field'}[key]
        cv2.putText(bgr, f'{sid} {label}  NCC={nccs[-1]:.3f}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)
        panels.append(bgr)
    gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
    row = [panels[0]]
    for pnl in panels[1:]:
        row += [gap, pnl]
    Path(p['out_img']).parent.mkdir(parents=True, exist_ok=True)
    ok_, buf = cv2.imencode('.jpg', np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok_:  # imencode + tofile：路径含中文时 cv2.imwrite 在 Windows 上会失败
        Path(p['out_img']).parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(p['out_img'])
    out = {'scene_id': sid, 'qc_ncc_before': nccs[0], 'qc_ncc_after': nccs[1]}
    if len(nccs) > 2:
        out['qc_ncc_after_field'] = nccs[2]
    return out


# =============================================================================
# 主进程辅助
# =============================================================================
class Runner:
    """统一的并行/串行执行器（Windows spawn 兼容）。"""

    def __init__(self, workers: int, init_args: tuple):
        self.workers = max(1, int(workers))
        self.init_args = init_args
        self.pool = None
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(max_workers=self.workers, initializer=_worker_init, initargs=init_args)
        else:
            _worker_init(*init_args)

    def map(self, fn, tasks: list, phase: tuple | None = None) -> list:
        """phase=(key, label)：开始一个进度阶段，每完成一个任务报告一次进度（图形界面用）。"""
        if phase is not None:
            progress.phase(phase[0], phase[1], len(tasks))
        if not tasks:
            return []
        out = []
        it = (fn(t) for t in tasks) if self.pool is None else self.pool.map(fn, tasks)
        for r in it:
            out.append(r)
            progress.tick()
        return out

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)


def intr_to_dict(intr: reg.CameraIntrinsics) -> dict:
    return dict(intr.__dict__)



def collect_scenes(sj: dict, rc: dict, origin: np.ndarray, only: set[str] | None) -> list[dict]:
    out = []
    for sid, s in sorted(sj['scenes'].items()):
        if only and sid not in only:
            continue
        bands = int(s['bands'])
        info = {k: s[k] for k in ('data_path', 'samples', 'lines', 'bands', 'data_type', 'byte_order',
                                  'header_offset', 'interleave')}
        info['band_numbers'] = select_band_numbers({'wavelengths': s.get('wavelengths', [])}, bands, rc)
        out.append({
            'scene_id': sid,
            'C_gnss': np.asarray(s['camera_xyz_gnss'], dtype=np.float64) - origin,
            'R_orig': np.asarray(s['world_to_camera_R_init'], dtype=np.float64),
            'sun_dir': np.asarray(s.get('sun_dir_xyz') or [np.nan] * 3, dtype=np.float64),
            'view_zenith_deg': float(s['view_zenith_deg']) if s.get('view_zenith_deg') is not None else float('nan'),
            'info': info,
        })
    return out


def read_cloud_xyz(path: Path) -> np.ndarray:
    if path.suffix.lower() == '.npy':
        return np.asarray(np.load(path, mmap_mode='r'), dtype=np.float64)[:, :3]
    if path.suffix.lower() == '.ply':
        from opf_hsi.plyio import read_ply_xyz
        p = read_ply_xyz(str(path))
        return np.column_stack([np.asarray(p['x'], dtype=np.float64), np.asarray(p['y'], dtype=np.float64),
                                np.asarray(p['z'], dtype=np.float64)])
    from opf_hsi.pcio import read_points   # las / laz / pcd / csv / txt
    xyz, _ = read_points(path)
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def prepare_point_cache(cloud_path: Path, rc: dict, origin: np.ndarray, cache_dir: Path, fresh: bool,
                        normal_workers: int = 4) -> dict:
    st = cloud_path.stat()
    signature = {'point_file': str(cloud_path), 'size': int(st.st_size), 'mtime': int(st.st_mtime),
                 'voxel_size_m': float(rc['voxel_size_m']), 'normal_k': int(rc['normal_k']),
                 'origin': [float(v) for v in origin], 'exclude_regions': rc.get('exclude_regions') or []}
    meta_path = cache_dir / 'reg_points_meta.json'
    needed = ['reg_points_local.npy', 'reg_normals.npy', 'reg_normal_conf.npy', 'reg_point_mask.npy']
    if not fresh and meta_path.exists() and all((cache_dir / n).exists() for n in needed):
        old = load_json(meta_path)
        if old.get('signature') == signature:
            log(f'复用配准点云缓存：{old.get("n_points")} 点')
            return old
    xyz = read_cloud_xyz(cloud_path)
    log(f'配准点云 {cloud_path.name}：{xyz.shape[0]} 点，体素 {rc["voxel_size_m"]} m 下采样 ...')
    ds = reg.voxel_downsample(xyz - origin[None, :], float(rc['voxel_size_m']))
    del xyz
    normals, conf = reg.estimate_normals(ds, k=int(rc['normal_k']), workers=normal_workers)
    mask = np.ones(ds.shape[0], dtype=bool)
    for region in rc.get('exclude_regions') or []:
        cxy = np.asarray(region['center_xy'], dtype=np.float64) - origin[:2]
        mask &= np.hypot(ds[:, 0] - cxy[0], ds[:, 1] - cxy[1]) > float(region.get('radius_m', 4.0))
    np.save(cache_dir / 'reg_points_local.npy', ds.astype(np.float32))
    np.save(cache_dir / 'reg_normals.npy', normals.astype(np.float32))
    np.save(cache_dir / 'reg_normal_conf.npy', conf.astype(np.float32))
    np.save(cache_dir / 'reg_point_mask.npy', mask)
    info = {'signature': signature, 'n_points': int(ds.shape[0]), 'n_excluded': int((~mask).sum())}
    save_json(info, meta_path)
    for f in cache_dir.glob('shade_g*.npy'):
        f.unlink()
    log(f'配准点云 {ds.shape[0]} 点（排除区 {int((~mask).sum())} 点）')
    return info


def prepare_shading(scenes: list[dict], rc: dict, cache_dir: Path, fresh: bool) -> None:
    sh = rc['shading']
    step = float(sh.get('sun_group_deg', 0.5))
    groups: dict[tuple, int] = {}
    reps: list[np.ndarray] = []
    for sc in scenes:
        s = sc['sun_dir']
        if np.all(np.isfinite(s)) and np.linalg.norm(s) > 1e-6:
            s = s / np.linalg.norm(s)
            zen = math.degrees(math.acos(np.clip(s[2], -1, 1)))
            az = (math.degrees(math.atan2(s[0], s[1])) + 360.0) % 360.0
            key = (round(zen / step), round(az / step))
        else:
            key = ('none',)
        if key not in groups:
            groups[key] = len(groups)
            if key != ('none',):
                reps.append(s)
            elif str(sh.get('fallback_sun', 'zenith')).lower() == 'zenith':
                reps.append(np.array([0.0, 0.0, 1.0]))
            else:
                reps.append(np.full(3, np.nan))
        sc['sun_group'] = groups[key]
    sig = {'groups': [[float(x) for x in r] for r in reps], 'shading': sh}
    sig_path = cache_dir / 'shade_meta.json'
    if (not fresh) and sig_path.exists() and load_json(sig_path) == sig and all(
            (cache_dir / f'shade_g{g:03d}.npy').exists() for g in range(len(reps))):
        log(f'复用结构渲染缓存（{len(reps)} 个太阳方向组）')
        return
    pts = np.load(cache_dir / 'reg_points_local.npy').astype(np.float64)
    nrm = np.load(cache_dir / 'reg_normals.npy')
    conf = np.load(cache_dir / 'reg_normal_conf.npy')
    for g, s in enumerate(reps):
        sun = None if not np.all(np.isfinite(s)) else s
        shade = reg.structure_shading(pts, nrm, conf, sun, grid_m=float(sh['shadow_grid_m']),
                                      tau_m=float(sh['canopy_light_depth_m']),
                                      lambert_weight=float(sh['lambert_weight']), ambient=float(sh['ambient']))
        np.save(cache_dir / f'shade_g{g:03d}.npy', shade.astype(np.float16))
    save_json(sig, sig_path)
    log(f'结构渲染（太阳阴影 + 法向）缓存完成：{len(reps)} 个太阳方向组')


def build_texture(runner: Runner, scenes: list[dict], state: dict, intr: reg.CameraIntrinsics, tex_cfg: dict,
                  n_points: int, out_path: Path, use_ids: set[str], field_paths: dict | None = None,
                  phase: tuple | None = None) -> dict:
    fp = field_paths or {}
    tasks = [{'scene_id': sc['scene_id'], 'intr': intr_to_dict(intr),
              'R': state[sc['scene_id']]['R'].tolist(), 'C': state[sc['scene_id']]['C'].tolist(),
              'scale': float(tex_cfg['scale']), 'stride': int(tex_cfg['pixel_stride']),
              'border_px': int(tex_cfg['border_px']), 'field_path': fp.get(sc['scene_id'])}
             for sc in scenes if sc['scene_id'] in use_ids]
    results = runner.map(_task_sample, tasks, phase=phase)
    ids = np.concatenate([r['ids'] for r in results]) if results else np.zeros(0, np.int32)
    vals = np.concatenate([r['vals'] for r in results]) if results else np.zeros(0, np.float32)
    med, mad, cnt = reg.robust_group_median(ids, vals, n_points, min_views=int(tex_cfg['min_views']))
    np.save(out_path, med.astype(np.float32))
    ok = cnt >= max(5, int(tex_cfg['min_views']))
    rel = (mad[ok] / np.maximum(med[ok], 1e-6)) if np.any(ok) else np.zeros(0)
    return {'path': str(out_path), 'textured_points': int(np.isfinite(med).sum()),
            'points_ge5_views': int(ok.sum()),
            'median_rel_mad': float(np.median(rel)) if rel.size else float('nan'),
            'mean_rel_mad': float(np.mean(rel)) if rel.size else float('nan')}


def run_joint(scenes_obs: list, intr: reg.CameraIntrinsics, intr_nom: reg.CameraIntrinsics, rc: dict,
              b0: np.ndarray, theta0: float = 0.0) -> dict:
    pri = rc['priors']
    jc = rc['joint']
    opts = reg.JointOptions(
        estimate_focal=bool(jc['estimate_focal']), estimate_k1=bool(jc['estimate_k1']),
        estimate_k2=bool(jc['estimate_k2']), estimate_principal_point=bool(jc['estimate_principal_point']),
        estimate_common_offset=bool(jc['estimate_common_offset']),
        estimate_gnss_rotation=bool(jc.get('estimate_gnss_rotation', True)),
        gnss_rotation_sigma_deg=float(pri.get('gnss_rotation_sigma_deg', 10.0)),
        focal_sigma_rel=float(pri['focal_sigma_rel']),
        k1_sigma=float(pri['k1_sigma']), k2_sigma=float(pri['k2_sigma']),
        pp_sigma_px=float(pri['principal_point_sigma_px']),
        common_offset_sigma_m=np.asarray(pri['common_offset_sigma_m'], dtype=np.float64),
        position_sigma_m=np.asarray(pri['position_sigma_m'], dtype=np.float64),
        rotation_sigma_deg=pri.get('rotation_sigma_deg'), pixel_sigma_px=float(pri.get('pixel_sigma_px', 1.0)),
        max_nfev=int(jc.get('max_nfev', 60)),
    )
    return reg.joint_adjust(scenes_obs, intr, opts, b0=b0, intr_nominal=intr_nom, theta0=theta0)


def fold_ids(uv: np.ndarray, W: int, H: int, n_folds: int, seed: int) -> np.ndarray:
    bx = np.clip((uv[:, 0] / W * 3).astype(int), 0, 2)
    by = np.clip((uv[:, 1] / H * 3).astype(int), 0, 2)
    block = by * 3 + bx
    perm = np.random.default_rng(seed).permutation(9)
    return perm[block] % n_folds


def reprojection_stats(res: np.ndarray) -> dict:
    e = np.hypot(res[:, 0], res[:, 1])
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {'rmse': np.nan, 'median': np.nan, 'p90': np.nan, 'n': 0}
    return {'rmse': float(np.sqrt(np.mean(e ** 2))), 'median': float(np.median(e)),
            'p90': float(np.percentile(e, 90)), 'n': int(e.size)}



# =============================================================================
# 主流程
# =============================================================================

def import_registration(cfg: dict, src: str, with_qc: bool = False) -> None:
    """把已有的 02_registration（cameras.json、fields/*.npz、报告）复制到本工程，并校验场景。"""
    import shutil
    src_dir = Path(str(src))
    if (src_dir / '02_registration').is_dir():
        src_dir = src_dir / '02_registration'
    cams_path = src_dir / 'cameras.json'
    if not cams_path.is_file():
        raise SystemExit(f'导入配准：{src_dir} 中没有 cameras.json')
    reg_dir = ensure_dir(cfg['dirs']['registration'])
    cams = load_json(cams_path)
    sj = load_json(Path(cfg['dirs']['scenes']) / 'scenes.json')
    need = sorted(sj['scenes'])
    have = sorted(cams.get('scenes', {}))
    missing = [s_ for s_ in need if s_ not in have]
    ok = [s_ for s_ in need if s_ in have and str(cams['scenes'][s_].get('status', '')).startswith('registered')]
    field_dir = ensure_dir(reg_dir / 'fields')
    n_fields = 0
    for sid in need:
        fp = (cams['scenes'].get(sid) or {}).get('displacement_field')
        if fp and (src_dir / fp).is_file():
            shutil.copy2(src_dir / fp, field_dir / Path(fp).name)
            n_fields += 1
    for name in ('cameras.json', 'registration_report.csv', 'registration_summary.json'):
        if (src_dir / name).is_file():
            shutil.copy2(src_dir / name, reg_dir / name)
    if with_qc and (src_dir / 'qc').is_dir():
        shutil.copytree(src_dir / 'qc', reg_dir / 'qc', dirs_exist_ok=True)
    errs = [float(cams['scenes'][s_].get('final_error_px')) for s_ in ok
            if cams['scenes'][s_].get('final_error_px') is not None]
    info = {'imported_from': str(src_dir), 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'scenes_in_01': len(need), 'scenes_registered': len(ok), 'scenes_missing': missing,
            'displacement_fields_copied': n_fields,
            'final_error_px_median': float(np.median(errs)) if errs else None,
            'final_error_px_max': float(np.max(errs)) if errs else None,
            'note': '影像与点云坐标系不变时可直接复用配准结果；如影像或点云坐标系有变化，请删除 import_from 重新配准。'}
    save_json(info, reg_dir / 'import_info.json')
    log(f'导入配准：{src_dir} → {reg_dir}；{len(ok)}/{len(need)} 景已配准，位移场 {n_fields} 个'
        + (f'；缺少 {missing}' if missing else '')
        + (f'；最终误差中位 {info["final_error_px_median"]:.2f} px（最大 {info["final_error_px_max"]:.2f} px）' if errs else ''))
    if len(ok) < 3:
        raise SystemExit('导入的配准结果中可用场景少于 3 景。')


def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 融合第 2 步：无控制点 LiDAR 驱动自动配准（或导入已有配准）')
    ap.add_argument('--config', required=True)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--scenes', default='', help='逗号分隔的 scene_id，仅处理这些场景（调试用）')
    ap.add_argument('--fresh-cache', action='store_true', help='重建点云/影像/渲染缓存')
    ap.add_argument('--import-from', default='', help='直接导入已有的 02_registration 目录（不重新配准）')
    ap.add_argument('--no-import', action='store_true', help='忽略配置中的 registration.import_from，重新配准')
    args = ap.parse_args()

    t_start = time.time()
    cfg = load_config(args.config)
    start_log(cfg, '02_register_scenes')
    rc = deep_merge(DEFAULT_REG_CFG, cfg.get('registration', {}) or {})
    src = args.import_from or ('' if args.no_import else str(rc.get('import_from') or ''))
    if src:
        import_registration(cfg, src, with_qc=bool(rc.get('import_qc_images', False)))
        log(f'完成（导入，{time.time() - t_start:.0f}s）')
        return
    if args.workers is not None:
        rc['workers'] = int(args.workers)
    reg_dir = ensure_dir(cfg['dirs']['registration'])
    cache_dir = ensure_dir(Path(cfg['dirs']['cache']) / 'registration')
    img_cache = ensure_dir(cache_dir / 'images')
    tex_dir = ensure_dir(cache_dir / 'texture')
    qc_dir = reg_dir / 'qc'
    if args.fresh_cache:
        for f in img_cache.glob('*.npz'):
            f.unlink()

    sj = load_json(Path(cfg['dirs']['scenes']) / 'scenes.json')
    origin = np.asarray(sj['origin_xyz'], dtype=np.float64)
    only = {s.strip() for s in args.scenes.split(',') if s.strip()} or None
    scenes = collect_scenes(sj, rc, origin, only)
    if len(scenes) < 3:
        raise SystemExit('可配准场景少于 3 景。')
    intr_nom = reg.CameraIntrinsics.from_camera_model(sj['camera_model'])
    log(f'场景 {len(scenes)} 景，影像 {intr_nom.width}x{intr_nom.height}，标称 FOV {sj["camera_model"]["fov_h_deg"]}°，'
        f'配准波段 {scenes[0]["info"]["band_numbers"]}')

    cloud_path = Path(str(sj.get('registration_pointcloud') or cfg['paths'].get('registration_pointcloud_ply')
                          or cfg['paths']['pointcloud_ply']))
    progress.phase('02.load', '读取配准点云、下采样与法向', 0)
    pinfo = prepare_point_cache(cloud_path, rc, origin, cache_dir, args.fresh_cache,
                                normal_workers=max(1, int(rc['workers'])))
    n_points = int(pinfo['n_points'])
    progress.phase('02.shade', '结构渲染缓存', 0)
    prepare_shading(scenes, rc, cache_dir, args.fresh_cache)

    state: dict[str, dict] = {}
    for sc in scenes:
        state[sc['scene_id']] = {'R': sc['R_orig'].copy(), 'C': sc['C_gnss'].copy(), 'R_init': sc['R_orig'].copy(),
                                 'status': 'init', 'struct': {}, 'texture': {}}
    static = {sc['scene_id']: dict(sc['info'], sun_group=sc['sun_group']) for sc in scenes}
    rc['_all_scales'] = sorted({float(rc['coarse_search']['scale'])} | {float(lv['scale']) for lv in rc['structure_levels']}
                               | {float(rc['texture_stage']['scale']), float(rc.get('qc_scale', 0.35))})
    runner = Runner(min(int(rc['workers']), len(scenes)), (str(cache_dir), str(img_cache), rc, static))
    intr = intr_nom
    b_est = np.zeros(3)
    theta_est = 0.0
    pri = rc['priors']
    min_inl = int(rc['min_inliers'])
    qcfg = rc['quality']
    tex_cfg = rc['texture_stage']
    levels = list(rc['structure_levels'])
    sc_by_id = {sc['scene_id']: sc for sc in scenes}
    summary: dict = {'stages': []}

    def _prior(sid: str) -> np.ndarray:
        return reg.gnss_to_local(sc_by_id[sid]['C_gnss'], b_est, theta_est)

    def _init_tasks(sids, mode: str, texture_path, with_current: bool) -> list:
        tasks = []
        for sid in sids:
            hyps = ([('current', state[sid]['R'])] if with_current else []) + [('gnss_brdf', state[sid]['R_init'])]
            tasks.append({'scene_id': sid, 'intr': intr_to_dict(intr), 'C': _prior(sid).tolist(),
                          'C_prior': _prior(sid).tolist(), 'position_sigma_m': list(pri['loose_position_sigma_m']),
                          'mode': mode, 'texture_path': texture_path, 'level': levels[0],
                          'hypotheses': [(n, np.asarray(R).tolist()) for n, R in hyps],
                          'view_zenith_deg': sc_by_id[sid]['view_zenith_deg']})
        return tasks

    def _classify(vals: dict) -> dict:
        if not vals:
            return {}
        nccs = np.array([v[0] for v in vals.values()], dtype=np.float64)
        ninl = np.array([v[1] for v in vals.values()], dtype=np.float64)
        med_ncc = float(np.nanmedian(nccs)) if np.any(np.isfinite(nccs)) else 0.0
        thr_ncc = max(float(qcfg['min_ncc_abs']), float(qcfg['min_ncc_rel']) * med_ncc)
        thr_n = max(float(min_inl), float(qcfg['min_inlier_rel']) * float(np.median(ninl)))
        return {sid: bool(np.isfinite(v[0]) and v[0] >= thr_ncc and v[1] >= thr_n) for sid, v in vals.items()}

    def _obs_list(match_sets: list, use: list) -> list:
        obs = []
        for sc in use:
            sid = sc['scene_id']
            Xs, uvs, ws = [], [], []
            for ms, wt in match_sets:
                m = ms.get(sid)
                if m is None or m['X'].shape[0] == 0:
                    continue
                Xs.append(m['X'])
                uvs.append(m['uv'])
                ws.append(m['w'] * wt)
            if Xs:
                obs.append(reg.SceneObs(sid, state[sid]['R'], sc['C_gnss'], np.vstack(Xs), np.vstack(uvs),
                                        np.concatenate(ws), C0=state[sid]['C']))
        return obs

    def _apply_joint(jr: dict) -> None:
        nonlocal intr, b_est, theta_est
        for r in jr['scenes']:
            state[r['scene_id']]['R'] = r['R']
            state[r['scene_id']]['C'] = r['C']
        intr = jr['intrinsics']
        b_est = jr['common_offset_m']
        theta_est = float(jr.get('gnss_rotation_rad', 0.0))

    try:
        # ---------------- 0. 初始位姿下的多视角一致性（对照） ----------------
        t0 = time.time()
        all_ids = {sc['scene_id'] for sc in scenes}
        init_state = {sid: {'R': st['R_init'], 'C': st['C'].copy()} for sid, st in state.items()}
        cons_init = build_texture(runner, scenes, init_state, intr_nom, tex_cfg, n_points, tex_dir / 'texture_init.npy',
                                  all_ids, phase=('02.init_cons', '初始位姿检查'))
        log(f'初始位姿多视角一致性（相对 MAD 中位数）{cons_init["median_rel_mad"]:.4f}（{time.time() - t0:.0f}s）')

        # ---------------- 1. 初值多假设检验 ----------------
        t0 = time.time()
        chosen: dict[str, int] = {}
        init_diag: dict[str, dict] = {}
        for r in runner.map(_task_init, _init_tasks(list(state), 'structure', None, False),
                            phase=('02.hyp', '初值多假设检验')):
            st = state[r['scene_id']]
            st['R'] = np.asarray(r['R'], dtype=np.float64)
            st['C'] = np.asarray(r['C'], dtype=np.float64)
            st['init_choice'] = {'chosen': r['chosen'], 'score': r['score'], 'n_inliers': r['n_inliers']}
            init_diag[r['scene_id']] = {'chosen': r['chosen'], 'candidates': r['diagnostics']}
            chosen[r['chosen']] = chosen.get(r['chosen'], 0) + 1
        log(f'初值多假设检验：{chosen}（{time.time() - t0:.0f}s）')

        # ---------------- 2. 结构配准（逐层） ----------------
        struct_matches: dict[str, dict] = {}
        b_estimated = False
        for li, lv in enumerate(levels):
            t0 = time.time()
            pos_sig = pri['position_sigma_m'] if b_estimated else pri['loose_position_sigma_m']
            tasks = [{'scene_id': sid, 'intr': intr_to_dict(intr), 'R': st['R'].tolist(), 'C': st['C'].tolist(),
                      'C_prior': (sc_by_id[sid]['C_gnss'] + b_est).tolist(), 'position_sigma_m': list(pos_sig),
                      'level': lv, 'mode': 'structure', 'texture_path': None, 'measure_after': li == len(levels) - 1}
                     for sid, st in state.items() if st['status'] != 'failed']
            n_ok = 0
            for r in runner.map(_task_level, tasks, phase=(f'02.struct{li + 1}', f'结构配准 第 {li + 1}/{len(levels)} 层')):
                st = state[r['scene_id']]
                if r['matches'] is not None:
                    st['R'] = np.asarray(r['R'], dtype=np.float64)
                    st['C'] = np.asarray(r['C'], dtype=np.float64)
                    st['struct'] = {'n_inliers': r['matches']['n_inliers'], 'rmse_px': r['matches']['rmse_px'],
                                    'ncc_after': r['ncc_after']}
                    struct_matches[r['scene_id']] = r['matches']
                    n_ok += 1
                else:
                    st['struct'] = {'status': r['status']}
                    struct_matches.pop(r['scene_id'], None)
                    st['status'] = 'failed'
            if bool(lv.get('solve_position', True)):
                d = np.array([state[s]['C'] - sc_by_id[s]['C_gnss'] for s in struct_matches])
                if d.shape[0] >= 5:
                    b_est = np.median(d, axis=0)
                    b_estimated = True
            rm = [state[s]['struct'].get('rmse_px', np.nan) for s in struct_matches]
            log(f'结构层 {li + 1}/{len(levels)}（scale={lv["scale"]}）：成功 {n_ok}/{len(tasks)} 景，'
                f'内点 RMSE 中位 {np.nanmedian(rm) if rm else np.nan:.2f}px（{time.time() - t0:.0f}s）')

        verdict = _classify({s: (state[s]['struct'].get('ncc_after', np.nan), state[s]['struct'].get('n_inliers', 0))
                             for s in struct_matches})
        for sid, st in state.items():
            if sid in struct_matches and verdict.get(sid, False):
                st['status'] = 'structure_ok'
            else:
                st['status'] = 'failed'
                struct_matches.pop(sid, None)
        good = [sc for sc in scenes if state[sc['scene_id']]['status'] != 'failed']
        failed_ids = [sc['scene_id'] for sc in scenes if state[sc['scene_id']]['status'] == 'failed']
        if failed_ids:
            log(f'结构阶段未通过质量判定（纹理阶段重试）：{failed_ids}')
        if len(good) < 3:
            raise RuntimeError(f'只有 {len(good)} 景结构配准成功，无法联合平差。可能原因：配准点云未覆盖影像视场、'
                               f'配准波段无纹理、初始位姿误差过大（检查 01_scenes/scene_table.csv）。')

        # ---------------- 3. 联合平差（结构） ----------------
        t0 = time.time()
        progress.phase('02.joint', '多景联合平差', 0)
        _apply_joint(run_joint(_obs_list([(struct_matches, 1.0)], good), intr, intr_nom, rc, b_est, theta_est))
        log(f'联合平差（结构）：b={np.round(b_est, 2).tolist()} m，θ={math.degrees(theta_est):.2f}°，'
            f'焦距比例 {intr.fx / intr_nom.fx:.4f}，k1={intr.k1:.4f}（{time.time() - t0:.0f}s）')

        # ---------------- 4. 纹理自举（含失败场景重试） ----------------
        final_matches = struct_matches
        final_sets = [(struct_matches, 1.0)]
        tex_matches: dict[str, dict] = {}
        lvt = {k: tex_cfg[k] for k in ('scale', 'patch', 'step', 'search', 'ncc_min', 'margin_min', 'gross_px',
                                        'inlier_px')}
        lvt.update({'iterations': 1, 'solve_position': True})
        if bool(tex_cfg.get('enabled', True)) and int(tex_cfg.get('iterations', 0)) > 0:
            for ti in range(int(tex_cfg['iterations'])):
                t0 = time.time()
                good_ids = {sc['scene_id'] for sc in good}
                tex_info = build_texture(runner, scenes, state, intr, tex_cfg, n_points,
                                         tex_dir / f'texture_iter{ti + 1}.npy', good_ids,
                                         phase=(f'02.tex{ti + 1}.build', f'纹理自举 第 {ti + 1} 轮：构建点云纹理'))
                texture_path = tex_info['path']
                tasks = [{'scene_id': sc['scene_id'], 'intr': intr_to_dict(intr), 'R': state[sc['scene_id']]['R'].tolist(),
                          'C': state[sc['scene_id']]['C'].tolist(), 'C_prior': _prior(sc['scene_id']).tolist(),
                          'position_sigma_m': list(pri['position_sigma_m']), 'level': lvt, 'mode': 'texture',
                          'texture_path': texture_path, 'measure_after': False} for sc in good]
                tex_matches, tex_quality = {}, {}
                for r in runner.map(_task_level, tasks, phase=(f'02.tex{ti + 1}.match', f'纹理自举 第 {ti + 1} 轮：影像匹配')):
                    st = state[r['scene_id']]
                    if r['matches'] is not None:
                        tex_matches[r['scene_id']] = r['matches']
                        st['texture'] = {'n_inliers': r['matches']['n_inliers'], 'rmse_px': r['matches']['rmse_px'],
                                         'ncc': r['ncc_before']}
                        tex_quality[r['scene_id']] = (r['ncc_before'], r['matches']['n_inliers'])
                    else:
                        st['texture'] = {'status': r['status']}
                retry_ids = [sid for sid in failed_ids if state[sid]['status'] == 'failed']
                if ti == 0 and retry_ids and tex_quality:
                    t1 = time.time()
                    for r in runner.map(_task_init, _init_tasks(retry_ids, 'texture', texture_path, True),
                                        phase=('02.retry.init', '失败场景重试：初值检验')):
                        state[r['scene_id']]['R'] = np.asarray(r['R'], dtype=np.float64)
                        state[r['scene_id']]['C'] = np.asarray(r['C'], dtype=np.float64)
                        state[r['scene_id']]['retry_choice'] = r['chosen']
                        init_diag.setdefault(r['scene_id'], {})['texture_retry'] = {'chosen': r['chosen'],
                                                                                     'candidates': r['diagnostics']}
                    tex_levels = [dict(lv, ncc_min=max(float(lv['ncc_min']), float(tex_cfg['ncc_min']) - 0.1))
                                  for lv in levels] + [dict(lvt, iterations=2)]
                    tasks = [{'scene_id': sid, 'intr': intr_to_dict(intr), 'R': state[sid]['R'].tolist(),
                              'C': state[sid]['C'].tolist(), 'C_prior': _prior(sid).tolist(),
                              'position_sigma_m': list(pri['position_sigma_m']), 'levels': tex_levels,
                              'mode': 'texture', 'texture_path': texture_path, 'measure_after': True}
                             for sid in retry_ids]
                    retry_res = {r['scene_id']: r for r in runner.map(_task_level, tasks,
                                                                      phase=('02.retry.match', '失败场景重试：匹配'))}
                    ref = dict(tex_quality)
                    ref.update({sid: (r['ncc_after'], r['matches']['n_inliers'])
                                for sid, r in retry_res.items() if r['matches'] is not None})
                    verdict = _classify(ref)
                    rescued = []
                    for sid, r in retry_res.items():
                        st = state[sid]
                        if r['matches'] is not None and verdict.get(sid, False):
                            st['R'] = np.asarray(r['R'], dtype=np.float64)
                            st['C'] = np.asarray(r['C'], dtype=np.float64)
                            st['status'] = 'rescued_by_texture'
                            st['texture'] = {'n_inliers': r['matches']['n_inliers'], 'rmse_px': r['matches']['rmse_px'],
                                             'ncc': r['ncc_after']}
                            tex_matches[sid] = r['matches']
                            good.append(sc_by_id[sid])
                            rescued.append(sid)
                        else:
                            st['R'] = st['R_init'].copy()
                            st['C'] = sc_by_id[sid]['C_gnss'].copy()
                    log(f'纹理重试：救回 {len(rescued)}/{len(retry_ids)} 景 {rescued}（{time.time() - t1:.0f}s）')
                sw = float(tex_cfg.get('structure_weight', 0.3))
                sets = [(tex_matches, 1.0)] + ([(struct_matches, sw)] if sw > 0 else [])
                _apply_joint(run_joint(_obs_list(sets, good), intr, intr_nom, rc, b_est, theta_est))
                final_matches = tex_matches if tex_matches else struct_matches
                final_sets = sets
                rm = [state[s]['texture'].get('rmse_px', np.nan) for s in tex_matches]
                log(f'纹理迭代 {ti + 1}/{tex_cfg["iterations"]}：一致性 {tex_info["median_rel_mad"]:.4f}，'
                    f'匹配 {len(tex_matches)}/{len(good)} 景，内点 RMSE 中位 {np.nanmedian(rm) if rm else np.nan:.2f}px，'
                    f'b={np.round(b_est, 2).tolist()} m，θ={math.degrees(theta_est):.2f}°，'
                    f'焦距比例 {intr.fx / intr_nom.fx:.4f}，k1={intr.k1:.4f}（{time.time() - t0:.0f}s）')
            good = [sc for sc in good if sc['scene_id'] in tex_matches]
            for sid, st in state.items():
                if sid not in {sc['scene_id'] for sc in good} and st['status'] != 'failed':
                    st['status'] = 'failed'
                    st['R'] = st['R_init'].copy()
                    st['C'] = sc_by_id[sid]['C_gnss'].copy()

        # ---------------- 5. 一致性与交叉验证 ----------------
        t0 = time.time()
        good_ids = {sc['scene_id'] for sc in good}
        cons_final = build_texture(runner, scenes, state, intr, tex_cfg, n_points, tex_dir / 'texture_final.npy', good_ids,
                                   phase=('02.cv.tex', '精度评估：一致性'))
        cons_init_same = build_texture(runner, scenes, init_state, intr_nom, tex_cfg, n_points,
                                       tex_dir / 'texture_init_same.npy', good_ids, phase=('02.cv.tex0', '精度评估：初始一致性'))
        per_scene_res = {}
        for sid in good_ids:
            m = final_matches.get(sid)
            if m is not None:
                u, v, _ = reg.project_points(m['X'], state[sid]['R'], state[sid]['C'], intr)
                per_scene_res[sid] = np.column_stack([u - m['uv'][:, 0], v - m['uv'][:, 1]])
        n_folds = int(rc.get('cross_validation_folds', 5))
        cv_res: dict[str, list] = {sid: [] for sid in good_ids}
        progress.phase('02.cv', '精度评估：交叉验证', max(0, n_folds))
        if n_folds >= 2:
            saved = {sid: (state[sid]['R'].copy(), state[sid]['C'].copy()) for sid in good_ids}
            seeds = {sc['scene_id']: k for k, sc in enumerate(good)}
            for f in range(n_folds):
                train = []
                for ms, wt in final_sets:
                    sub = {}
                    for sid, m in ms.items():
                        keep = (fold_ids(m['uv'], intr.width, intr.height, n_folds, seeds[sid]) != f
                                if sid in seeds else np.ones(m['X'].shape[0], dtype=bool))
                        sub[sid] = {'X': m['X'][keep], 'uv': m['uv'][keep], 'w': m['w'][keep]}
                    train.append((sub, wt))
                jr_f = run_joint(_obs_list(train, good), intr, intr_nom, rc, b_est, theta_est)
                for r in jr_f['scenes']:
                    sid = r['scene_id']
                    m = final_matches.get(sid)
                    if m is None:
                        continue
                    te = fold_ids(m['uv'], intr.width, intr.height, n_folds, seeds[sid]) == f
                    if np.any(te):
                        u, v, _ = reg.project_points(m['X'][te], r['R'], r['C'], jr_f['intrinsics'])
                        cv_res[sid].append(np.column_stack([u - m['uv'][te, 0], v - m['uv'][te, 1]]))
                for sid, (R_, C_) in saved.items():
                    state[sid]['R'], state[sid]['C'] = R_.copy(), C_.copy()
                progress.tick()
        log(f'多视角一致性 {cons_init_same["median_rel_mad"]:.4f} → {cons_final["median_rel_mad"]:.4f}；'
            f'交叉验证 {n_folds} 折完成（{time.time() - t0:.0f}s）')

        # ---------------- 5b. 局部位移场（刚性相机模型之外的平滑残差） ----------------
        lf = rc['local_fields']
        field_stats: dict[str, dict] = {}
        field_paths: dict[str, str] = {}
        cons_field = None
        if bool(lf.get('enabled', True)) and good_ids:
            fdir = ensure_dir(reg_dir / 'fields')
            tex_path = str(tex_dir / 'texture_final.npy')
            n_it = max(1, int(lf.get('iterations', 1)))
            for it in range(n_it):
                t0 = time.time()
                tasks = [{'scene_id': sid, 'intr': intr_to_dict(intr), 'R': state[sid]['R'].tolist(),
                          'C': state[sid]['C'].tolist(), 'texture_path': tex_path, 'lf': lf,
                          'out_path': str(fdir / f'{sid}.npz')} for sid in sorted(good_ids)]
                field_stats, field_paths = {}, {}
                for r in runner.map(_task_field, tasks, phase=(f'02.field{it + 1}', f'局部位移场 第 {it + 1}/{n_it} 轮')):
                    field_stats[r['scene_id']] = r
                    if r.get('ok'):
                        field_paths[r['scene_id']] = r['path']
                ok_stats = [v for v in field_stats.values() if v.get('ok')]
                log(f'局部位移场 {it + 1}/{n_it}：{len(ok_stats)}/{len(tasks)} 景；密集匹配残差中位 '
                    f'{np.median([v["rigid_median_px"] for v in ok_stats]) if ok_stats else np.nan:.2f}px → 位移场留出检验 '
                    f'{np.nanmedian([v["holdout_median_px"] for v in ok_stats]) if ok_stats else np.nan:.2f}px，'
                    f'位移场 RMS 中位 {np.median([v["field_rms_px"] for v in ok_stats]) if ok_stats else np.nan:.2f}px'
                    f'（{time.time() - t0:.0f}s）')
                cons_field = build_texture(runner, scenes, state, intr, tex_cfg, n_points,
                                           tex_dir / f'texture_field{it + 1}.npy', good_ids, field_paths,
                                           phase=(f'02.field{it + 1}.tex', f'局部位移场 第 {it + 1}/{n_it} 轮：一致性'))
                tex_path = cons_field['path']
            log(f'加局部位移场后多视角一致性 {cons_final["median_rel_mad"]:.4f} → {cons_field["median_rel_mad"]:.4f}')

        # ---------------- 5c. 独立检验：相邻影像同名点（不依赖点云纹理） ----------------
        pc = rc['pairwise_check']
        pair_stats: dict[str, dict] = {}
        if bool(pc.get('enabled', True)) and len(good_ids) >= 2:
            t0 = time.time()
            ids_ = sorted(good_ids)
            Pos = np.array([state[s_]['C'] for s_ in ids_])
            Ax = np.array([np.asarray(state[s_]['R'])[2] for s_ in ids_])
            tasks = []
            for a, sid in enumerate(ids_):
                ang = np.degrees(np.arccos(np.clip(Ax @ Ax[a], -1.0, 1.0)))
                score = ang + np.linalg.norm(Pos - Pos[a], axis=1) / 10.0
                score[a] = np.inf
                for b in np.argsort(score)[:max(1, int(pc.get('neighbours', 1)))]:
                    sid_j = ids_[b]
                    tasks.append({'scene_i': sid, 'scene_j': sid_j, 'pc': pc,
                                  'cam_i': {'intr': intr_to_dict(intr), 'R': state[sid]['R'].tolist(), 'C': state[sid]['C'].tolist()},
                                  'cam_j': {'intr': intr_to_dict(intr), 'R': state[sid_j]['R'].tolist(),
                                            'C': state[sid_j]['C'].tolist()},
                                  'field_i': field_paths.get(sid), 'field_j': field_paths.get(sid_j)})
            for r in runner.map(_task_pair, tasks, phase=('02.pair', '独立检验（相邻影像）')):
                pair_stats.setdefault(r['scene_i'], r)
            rig = [v['rigid_median_px'] for v in pair_stats.values() if 'rigid_median_px' in v]
            fld = [v['field_median_px'] for v in pair_stats.values() if 'field_median_px' in v]
            log(f'独立检验（相邻影像同名点，{len(tasks)} 对）：相对误差中位 刚性 {np.median(rig) if rig else np.nan:.2f}px'
                + (f' → 加局部位移场 {np.median(fld):.2f}px' if fld else '') + f'（{time.time() - t0:.0f}s）')

        # ---------------- 6. 报告与输出 ----------------
        rows = []
        for sc in scenes:
            sid = sc['scene_id']
            st = state[sid]
            ok = sid in good_ids
            row = {'scene_id': sid,
                   'status': ('registered_rescued' if st['status'] == 'rescued_by_texture' else 'registered') if ok
                   else 'failed_kept_initial',
                   'view_zenith_deg': sc['view_zenith_deg'],
                   'init_hypothesis': (st.get('init_choice') or {}).get('chosen'),
                   'retry_hypothesis': st.get('retry_choice'),
                   'structure_ncc': st['struct'].get('ncc_after'), 'texture_ncc': st['texture'].get('ncc')}
            if ok:
                m = final_matches[sid]
                s1 = reprojection_stats(per_scene_res[sid])
                u, v, _ = reg.project_points(m['X'], sc['R_orig'], sc['C_gnss'], intr_nom)
                s0 = reprojection_stats(np.column_stack([u - m['uv'][:, 0], v - m['uv'][:, 1]]))
                s2 = reprojection_stats(np.vstack(cv_res[sid])) if cv_res.get(sid) else {'median': np.nan, 'p90': np.nan}
                dl = st['C'] - reg.gnss_to_local(sc['C_gnss'], b_est, theta_est)
                row.update({'n_matches': s1['n'], 'fit_median_px': s1['median'], 'fit_p90_px': s1['p90'],
                            'cv_median_px': s2['median'], 'cv_p90_px': s2['p90'],
                            'initial_pose_error_median_px': s0['median'],
                            'camera_shift_from_gnss_m': float(np.linalg.norm(st['C'] - sc['C_gnss'])),
                            'residual_gnss_error_e_m': dl[0], 'residual_gnss_error_n_m': dl[1],
                            'residual_gnss_error_u_m': dl[2],
                            'rotation_change_deg': reg.rotation_angle_deg(st['R'], sc['R_orig'])})
                fs_ = field_stats.get(sid, {})
                ps_ = pair_stats.get(sid, {})
                row.update({'dense_rigid_median_px': fs_.get('rigid_median_px'),
                            'field_holdout_median_px': fs_.get('holdout_median_px'),
                            'field_holdout_p90_px': fs_.get('holdout_p90_px'), 'field_rms_px': fs_.get('field_rms_px'),
                            'pair_scene': ps_.get('scene_j'), 'pair_rigid_median_px': ps_.get('rigid_median_px'),
                            'pair_field_median_px': ps_.get('field_median_px')})
                if fs_.get('ok') and np.isfinite(fs_.get('holdout_median_px', np.nan)):
                    row['final_error_px'] = fs_['holdout_median_px']
                    row['final_error_p90_px'] = fs_['holdout_p90_px']
                else:
                    row['final_error_px'] = s2['median'] if np.isfinite(s2['median']) else s1['median']
                    row['final_error_p90_px'] = s2['p90'] if np.isfinite(s2['p90']) else s1['p90']
                if (s2['p90'] if np.isfinite(s2['p90']) else s1['p90']) > float(rc['max_final_rmse_px']):
                    row['status'] = 'registered_high_residual'
            rows.append(row)
        report = pd.DataFrame(rows)
        if 'texture_ncc' in report:
            tq = pd.to_numeric(report['texture_ncc'], errors='coerce')
            regm = report['status'].str.startswith('registered')
            low = regm & (tq < float(qcfg['min_ncc_rel']) * float(tq[regm].median()))
            report.loc[low, 'status'] = 'registered_low_similarity'

        cam_fields = intr.to_camera_model_fields()
        cams = {}
        for sc in scenes:
            sid = sc['scene_id']
            st = state[sid]
            ok = sid in good_ids
            cm = dict(sj['camera_model'])
            if ok:
                cm.update(cam_fields)
            row = report.loc[report['scene_id'] == sid].iloc[0]
            def _num(key):
                v = row.get(key, np.nan) if ok else np.nan
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    return None
                return v if np.isfinite(v) else None
            cams[sid] = {'status': str(row['status']),
                         'camera_xyz': (st['C'] + origin).tolist(), 'world_to_camera_R': np.asarray(st['R']).tolist(),
                         'camera_model': cm,
                         'cv_median_px': _num('cv_median_px'), 'cv_p90_px': _num('cv_p90_px'),
                         'final_error_px': _num('final_error_px'), 'final_error_p90_px': _num('final_error_p90_px'),
                         'displacement_field': (f'fields/{sid}.npz' if (ok and sid in field_paths) else None)}
        save_json({'origin_xyz': origin.tolist(), 'common_gnss_offset_m': b_est.tolist(),
                   'gnss_frame_rotation_deg': math.degrees(theta_est), 'camera_model_estimated': cam_fields,
                   'camera_model_nominal': intr_nom.to_camera_model_fields(), 'scenes': cams},
                  reg_dir / 'cameras.json')

        if bool(rc.get('write_qc', True)):
            t0 = time.time()
            tasks = [{'scene_id': sc['scene_id'], 'scale': float(rc.get('qc_scale', 0.35)),
                      'texture_path': cons_field['path'] if cons_field else str(tex_dir / 'texture_final.npy'),
                      'R_before': sc['R_orig'].tolist(), 'C_before': sc['C_gnss'].tolist(), 'intr_before': intr_to_dict(intr_nom),
                      'R_after': state[sc['scene_id']]['R'].tolist(), 'C_after': state[sc['scene_id']]['C'].tolist(),
                      'intr_after': intr_to_dict(intr if sc['scene_id'] in good_ids else intr_nom),
                      'out_img': str(qc_dir / f'{sc["scene_id"]}_qc.jpg'),
                      'field_path': field_paths.get(sc['scene_id'])} for sc in scenes]
            qc = {r['scene_id']: r for r in runner.map(_task_qc, tasks, phase=('02.qc', '生成 QC 对比图'))}
            report['qc_ncc_before'] = report['scene_id'].map(lambda s: qc.get(s, {}).get('qc_ncc_before'))
            report['qc_ncc_after'] = report['scene_id'].map(lambda s: qc.get(s, {}).get('qc_ncc_after'))
            report['qc_ncc_after_field'] = report['scene_id'].map(lambda s: qc.get(s, {}).get('qc_ncc_after_field'))
            log(f'QC 图：{qc_dir}（{time.time() - t0:.0f}s）')
        write_csv(report, reg_dir / 'registration_report.csv')

        regd = report[report['status'].str.startswith('registered')]

        def _med(col):
            v = pd.to_numeric(regd.get(col, pd.Series(dtype=float)), errors='coerce').dropna()
            return float(v.median()) if len(v) else None

        summary.update({
            'scenes_total': len(scenes), 'scenes_registered': int(len(regd)),
            'scenes_failed': report.loc[~report['status'].str.startswith('registered'), 'scene_id'].tolist(),
            'status_counts': report['status'].value_counts().to_dict(),
            'common_gnss_offset_m': {'east': float(b_est[0]), 'north': float(b_est[1]), 'up': float(b_est[2])},
            'gnss_frame_rotation_deg': float(math.degrees(theta_est)),
            'camera_model_nominal': intr_nom.to_camera_model_fields(), 'camera_model_estimated': cam_fields,
            'median_initial_pose_error_px': _med('initial_pose_error_median_px'),
            'median_fit_median_px': _med('fit_median_px'), 'median_cv_median_px': _med('cv_median_px'),
            'median_cv_p90_px': _med('cv_p90_px'),
            'worst_cv_p90_px': float(pd.to_numeric(regd.get('cv_p90_px'), errors='coerce').max()) if len(regd) else None,
            'multiview_consistency_rel_mad': {'initial': cons_init_same['median_rel_mad'], 'final': cons_final['median_rel_mad'],
                                              'with_local_fields': cons_field['median_rel_mad'] if cons_field else None},
            'median_dense_rigid_px': _med('dense_rigid_median_px'), 'median_field_holdout_px': _med('field_holdout_median_px'),
            'median_pair_rigid_px': _med('pair_rigid_median_px'), 'median_pair_field_px': _med('pair_field_median_px'),
            'median_final_error_px': _med('final_error_px'),
            'point_cache': pinfo, 'runtime_s': float(time.time() - t_start),
            'init_hypotheses': init_diag,
            'note': '像素为全分辨率像素；cv_* 为空间分块交叉验证的留出残差（未参与拟合）。',
        })
        save_json(summary, reg_dir / 'registration_summary.json')

        def _f(v):
            return 'n/a' if v is None else f'{v:.2f}'
        log('================ 配准摘要 ================')
        log(f'成功 {summary["scenes_registered"]}/{summary["scenes_total"]} 景；失败 {summary["scenes_failed"]}')
        log(f'GNSS→点云：平移 b = ({b_est[0]:.2f}, {b_est[1]:.2f}, {b_est[2]:.2f}) m，水平旋转 θ = {math.degrees(theta_est):.2f}°；'
            f'FOV {intr_nom.to_camera_model_fields()["fov_h_deg"]:.3f}° → {cam_fields["fov_h_deg"]:.3f}°，k1={intr.k1:.4f}')
        log(f'逐景误差中位数（全分辨率像素）：初始位姿 {_f(summary["median_initial_pose_error_px"])}，'
            f'刚性配准后留出残差 {_f(summary["median_cv_median_px"])}（P90 {_f(summary["median_cv_p90_px"])}，'
            f'最差景 P90 {_f(summary["worst_cv_p90_px"])}）')
        if summary.get('median_field_holdout_px') is not None:
            log(f'加局部位移场：密集匹配残差 {_f(summary["median_dense_rigid_px"])} → 留出检验 '
                f'{_f(summary["median_field_holdout_px"])}；独立检验（相邻影像相对误差）'
                f'{_f(summary["median_pair_rigid_px"])} → {_f(summary["median_pair_field_px"])}')
        log(f'输出：{reg_dir}（总耗时 {time.time() - t_start:.0f}s）')
        if summary['scenes_registered'] < len(scenes):
            log('[WARN] 有场景未配准成功，第 3 步默认不使用这些场景（fusion.use_failed_scenes=false）。')
    finally:
        runner.close()


if __name__ == '__main__':
    main()
