# -*- coding: utf-8 -*-
"""
04_fuse_pointcloud.py —— 多视角加权融合点云与支撑尺度统计（hpf_v1 融合第 4 步）
==========================================================================

输入：03_observations\\（units.npz、points.npz、scene_*.npz、observations_meta.json）

每个支撑单元的融合光谱 = 全部“清晰观测”（p_self ≥ clear_min_p_self 且 f_valid ≥ clear_min_f_valid）的加权平均，
权重同 03 步（配准精度 × 足迹纯度）；没有清晰观测的单元退回使用全部观测，并在 fused_from_clear 中标为 0。
点继承所在单元的值（点的光谱支撑就是单元的足迹，约 0.25 m，不是点状测量）。

这是供可视化与空间分析的“代表光谱”产品；它依赖于可用视角与权重，不是与观测几何无关的本征反射率。
方向重建与验证使用 03 步的逐视角观测表（见 reconstruction 与 lovo）。

输出（<fusion>\\04_fusion）
  hpf_<点云名>.laz        融合点云：所选反射率波段、原始指数（如 NDVI 和 NDWI）、RGB 预览、观测视角数、跨视角离散度、
                          逐点光照几何（太阳可见度、天空可视因子、光照类别 1 阴影/2 半阴影/3 受光、冠层深度、离地高度）、
                          所属单元号与原点云的标准字段
  fusion_summary.json     点数、去重、单元数、观测数、足迹（物方/像方）、纯度与清晰观测比例、每单元视角数等支撑尺度统计
  scene_contributions.csv 每景的观测单元数、清晰观测比例、斜距、足迹像素数
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from opf_hsi.common import ensure_dir, load_config, load_json, save_json, start_log, write_csv


def log(msg: str) -> None:
    print(f'[04 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 融合第 4 步：多视角加权融合点云')
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    start_log(cfg, '04_fuse_pointcloud')
    fc = cfg.get('fusion', {}) or {}
    min_ps = float(fc.get('clear_min_p_self', 0.5))
    min_fv = float(fc.get('clear_min_f_valid', 0.9))
    obs_dir = Path(cfg['dirs']['observations'])
    out_dir = ensure_dir(cfg['dirs']['fusion'])
    meta = load_json(obs_dir / 'observations_meta.json')
    names = meta['band_names']
    wls = np.asarray(meta['wavelengths_nm'], dtype=np.float64)
    physical = np.flatnonzero(wls > 0)
    bc = cfg.get('bands', {}) or {}
    numbered_subset = (bc.get('mode', 'subset') == 'subset' and bool(bc.get('subset_indices'))
                       and not bc.get('wavelengths_nm'))
    if numbered_subset and sorted({int(b) - 1 for b in bc['subset_indices']}) != meta['bands_0based']:
        raise ValueError('观测表与配置的波段号不同，请先用同一配置运行 03_build_observations.py')
    nb = len(names)
    with np.load(obs_dir / 'units.npz') as z:
        units = {k: z[k] for k in z.files}
    nU = units['n_points'].size

    S1 = np.zeros((nU, nb))
    S2 = np.zeros((nU, nb))
    Wc = np.zeros(nU)
    S1a = np.zeros((nU, nb))
    Wa = np.zeros(nU)
    n_all = np.zeros(nU, np.int32)
    n_clear = np.zeros(nU, np.int32)
    vz_sum = np.zeros(nU)
    rows = []
    allv = {'h_px': [], 'range_m': [], 'p_self': [], 'f_valid': []}
    qa_p = obs_dir.parent / 'scene_qa.json'
    qa_ex = set((load_json(qa_p).get('excluded') or []) if qa_p.exists() else [])
    if qa_ex:
        log(f'逐景辐射一致性检查剔除 {sorted(qa_ex)}（scene_qa.json）')
    for sid in meta['scenes']:
        if sid in qa_ex:
            continue
        p = obs_dir / f'scene_{sid}.npz'
        if not p.exists():
            log(f'缺少 {p.name}，跳过')
            continue
        with np.load(p) as z:
            u = z['unit'].astype(np.int64)
            if not u.size:
                continue
            y = z['vals'].astype(np.float64)
            w = z['w'].astype(np.float64)
            clear = (z['p_self'] >= min_ps) & (z['f_valid'] >= min_fv) & np.all(np.isfinite(y), axis=1)
            vz = np.degrees(np.arccos(np.clip(z['vz'].astype(np.float64), -1, 1)))
            for k in allv:
                allv[k].append(z[k][::7].astype(np.float32))
            h_med = float(np.median(z['h_px'])) * 2.0
            rng_med = float(np.median(z['range_m']))
        n_all[u] += 1
        fin = np.all(np.isfinite(y), axis=1)
        np.add.at(S1a, u[fin], w[fin, None] * y[fin])
        np.add.at(Wa, u[fin], w[fin])
        uc, yc, wc = u[clear], y[clear], w[clear]
        np.add.at(S1, uc, wc[:, None] * yc)
        np.add.at(S2, uc, wc[:, None] * yc * yc)
        np.add.at(Wc, uc, wc)
        np.add.at(vz_sum, uc, wc * vz[clear])
        n_clear[uc] += 1
        rows.append({'scene_id': sid, 'units_observed': int(u.size), 'clear_fraction': float(clear.mean()),
                     'median_range_m': rng_med, 'median_footprint_px': h_med,
                     'solar_zenith_deg': meta['solar'][sid]['solar_zenith_deg'],
                     'registration_weight': meta['solar'][sid]['registration_weight']})
    has_c = Wc > 0
    has_a = Wa > 0
    fused = np.full((nU, nb), np.nan)
    fused[has_c] = S1[has_c] / Wc[has_c, None]
    fb = has_a & ~has_c
    fused[fb] = S1a[fb] / Wa[fb, None]
    var = np.zeros((nU, nb))
    var[has_c] = np.maximum(S2[has_c] / Wc[has_c, None] - fused[has_c] ** 2, 0)
    cv = np.where(has_c[:, None], np.sqrt(var) / np.maximum(np.abs(fused), 1e-6), np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            view_cv = np.nanmean(cv[:, physical], axis=1) if physical.size else np.full(nU, np.nan)
    mean_vz = np.where(has_c, vz_sum / np.maximum(Wc, 1e-12), np.nan)
    # 编号配置直接融合所选指数。旧波长配置沿用融合反射率计算 NDVI 的方式。
    extra_ndvi = None
    ndvi_source = 'ENVI band 165' if 'NDVI' in names else None
    if 'NDVI' not in names and not numbered_subset and physical.size:
        nd_cfg = bc.get('ndvi') or {'red_nm': 670, 'nir_nm': 850}
        jr = physical[np.argmin(np.abs(wls[physical] - float(nd_cfg['red_nm'])))]
        jn = physical[np.argmin(np.abs(wls[physical] - float(nd_cfg['nir_nm'])))]
        with np.errstate(divide='ignore', invalid='ignore'):
            extra_ndvi = (fused[:, jn] - fused[:, jr]) / (fused[:, jn] + fused[:, jr])
        extra_ndvi[~np.isfinite(extra_ndvi)] = np.nan
        ndvi_source = f'({names[jn]} - {names[jr]}) / ({names[jn]} + {names[jr]})'

    # ---- 写点云 ----
    with np.load(obs_dir / 'points.npz') as z:
        pts = {k: z[k] for k in z.files}
    pu = pts['unit'].astype(np.int64)
    fields = {}
    for j, nm in enumerate(names):
        fields[nm] = fused[pu, j].astype(np.float32)
    if extra_ndvi is not None:
        fields['NDVI'] = extra_ndvi[pu].astype(np.float32)
    fields.update({
        'n_views': n_all[pu].astype(np.int16), 'n_clear_views': n_clear[pu].astype(np.int16),
        'fused_from_clear': has_c[pu].astype(np.uint8), 'view_cv': view_cv[pu].astype(np.float32),
        'mean_view_zenith_deg': mean_vz[pu].astype(np.float32),
        'sun_visibility': pts['sun_visibility'].astype(np.float32), 'sky_view_factor': pts['sky_view_factor'].astype(np.float32),
        'illumination_class': pts['illumination_class'].astype(np.uint8),
        'depth_below_canopy_m': pts['depth_below_canopy_m'].astype(np.float32),
        'height_above_ground_m': pts['height_above_ground_m'].astype(np.float32),
        'support_unit': pts['unit'].astype(np.int32),
    })
    for k, v in pts.items():
        if k.startswith('src_'):
            fields[k[4:]] = v
    # RGB 预览（650/550/450 nm，2–98% 拉伸）
    rgb = np.zeros((pu.size, 3), np.uint8)
    for c_, target in enumerate((650.0, 550.0, 450.0)):
        if not physical.size:
            break
        j = physical[np.argmin(np.abs(wls[physical] - target))]
        x = fields[names[j]]
        fin = np.isfinite(x)
        if fin.any():
            lo, hi = np.percentile(x[fin], [2, 98])
            rgb[fin, c_] = np.clip((x[fin] - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    from opf_hsi.pcio import check_writer, write_points
    fmt = check_writer(str(fc.get('output_format', 'laz')))
    out_path = write_points(out_dir / f'hpf_{cfg["project"]["pointcloud_stem"]}.{fmt}', pts['xyz'], fields, rgb=rgb, fmt=fmt)
    write_csv(pd.DataFrame(rows), out_dir / 'scene_contributions.csv')

    hp = np.concatenate(allv['h_px']) * 2.0
    rg = np.concatenate(allv['range_m'])
    ps = np.concatenate(allv['p_self'])
    fv = np.concatenate(allv['f_valid'])
    obs_units = n_all > 0
    prep = meta['prepare']
    summary = {
        'pointcloud': prep['pointcloud'], 'output_pointcloud': str(out_path),
        'points_in_file': prep['points_in'], 'duplicate_points_removed': prep['points_duplicate_removed'],
        'points_written': int(pu.size),
        'support': {
            'definition': 'support unit = 3-D voxel of edge s containing LiDAR points; observation = area-average of '
                          'white-reference reflectance over an object-space square window of side s centred on the '
                          "unit's projection (same object-space size for every view)",
            'support_m': meta['support_m'], 'units_total': int(nU), 'units_observed': int(obs_units.sum()),
            'units_with_clear_obs': int(has_c.sum()), 'mean_points_per_unit': prep['mean_points_per_unit'],
            'footprint_px_median': float(np.median(hp)), 'footprint_px_p5_p95': [float(np.percentile(hp, 5)), float(np.percentile(hp, 95))],
            'native_spectral_pixel_px': 4.6,
            'slant_range_m_median': float(np.median(rg)), 'slant_range_m_p5_p95': [float(np.percentile(rg, 5)), float(np.percentile(rg, 95))],
            'p_self_median': float(np.median(ps)), 'clear_fraction': float(np.mean((ps >= min_ps) & (fv >= min_fv))),
        },
        'views_per_unit': {'mean': float(n_all[obs_units].mean()), 'median': float(np.median(n_all[obs_units])),
                           'mean_clear': float(n_clear[has_c].mean()) if has_c.any() else 0.0,
                           'median_clear': float(np.median(n_clear[has_c])) if has_c.any() else 0.0},
        'observations_total': int(n_all.sum()), 'observations_clear': int(n_clear.sum()),
        'points_observed': int(obs_units[pu].sum()),
        'illumination_class_points': prep['illumination_class_counts'],
        'band_names': names + (['NDVI'] if extra_ndvi is not None else []), 'ndvi': ndvi_source,
        'source_band_numbers': {name: i + 1 for name, i in zip(names, meta['bands_0based'])},
        'band_statistics': {nm: {'median': float(np.nanmedian(fused[:, j])), 'p5': float(np.nanpercentile(fused[:, j], 5)),
                                 'p95': float(np.nanpercentile(fused[:, j], 95))} for j, nm in enumerate(names)},
        'runtime_s': float(time.time() - t0),
    }
    # 多尺度支撑单元的概况（各尺度 03_observations\s<尺度>\observations_meta.json）
    from opf_hsi.common import observation_dir, support_scales
    ms = {}
    for s_ in support_scales(cfg):
        mp = observation_dir(cfg, s_) / 'observations_meta.json'
        if not mp.exists():
            continue
        m_ = load_json(mp)
        st = [v for v in (m_.get('scene_stats') or {}).values() if v and v.get('n_units', 0) > 0]
        n_obs = sum(int(v['n_units']) for v in st)
        ms[f'{s_:.2f}'] = {'units': m_.get('prepare', {}).get('units'),
                           'mean_points_per_unit': m_.get('prepare', {}).get('mean_points_per_unit'),
                           'observations': n_obs,
                           'clear_fraction': float(sum(v['frac_clear'] * v['n_units'] for v in st) / max(n_obs, 1)),
                           'footprint_px_median': float(np.median([v['median_h_px'] for v in st]) * 2.0) if st else None,
                           'windows_m': m_.get('windows_m')}
    summary['scales'] = ms
    save_json(summary, out_dir / 'fusion_summary.json')
    log(f'融合点云 {out_path}（{pu.size} 点；有观测单元 {int(obs_units.sum())}/{nU}；'
        f'每单元平均 {summary["views_per_unit"]["mean"]:.1f} 景，清晰观测 {summary["support"]["clear_fraction"]:.0%}）')
    log(f'足迹：物方 {meta["support_m"]} m，像方中位 {summary["support"]["footprint_px_median"]:.1f} px，'
        f'斜距中位 {summary["support"]["slant_range_m_median"]:.0f} m（{time.time() - t0:.0f}s）')


if __name__ == '__main__':
    main()
