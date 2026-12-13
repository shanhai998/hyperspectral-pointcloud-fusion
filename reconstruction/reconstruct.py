# -*- coding: utf-8 -*-
"""
reconstruct.py —— 方向反射（BRF）重建与虚拟观测产品（hpf_v1）

默认 final=PDR，直接采用14项共享观测几何响应，加同一点训练视角
残差的稳健方向克里金。PDR默认不含九项显式LiDAR回归描述量、结构变系数或逐景
辐照度归一化；其他模型及显式配置覆盖按所选spec与配置执行。LiDAR仍用于点位置、
影像关联和可见性。输入是否逐点、保留哪些波段及是否抽样由观测导出元数据决定。

选择PDR时，结果与日志写入配置的reconstruction目录下的PDR子目录，保护历史模型
结果。显式选择其他模型沿用原目录规则。现存hdrf文件名和产物字段保持兼容，文稿
将其反射因子统一表述为BRF；文件名不是采用旧HDRF主模型的标志。

主要产品：model_coefficients.json、hdrf_<点云名>.laz、virtual_views.npz、
scene_table.csv、application_metrics.json、atmosphere_diagnostics.json及
reconstruction_summary.json。R<波长>_nadir等字段记录目标虚拟方向的BRF；
R<波长>_mean记录所选模型尺度上的训练观测均值。该通用产品入口区别于论文的
60景、全点、164波段主LOVO；后者使用run/pdr/01_run_pdr_full_spectrum.py。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from hdrf import model as M
from hdrf.data import add_view_terms, load_observations
from hdrf.physics import path_terms, irradiance_factor
from hdrf.runtime import report_bands, clear_thresholds, save_json, setup, write_csv


def cluster_se(data, spec, fm: M.FittedModel, X: np.ndarray, Y: np.ndarray, w: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """
    linear 形式系数 γ 的聚类稳健（10 m 分块）标准误：V = G⁻¹ (Σ_c S_c S_cᵀ) G⁻¹，S_c = Σ_{o∈c} w ȳ e (z ⊗ dx)。
    返回 (B, A, q)。
    """
    nU = int(data.units['n_points'].size)
    unit = data['unit'].astype(np.int64)
    B, A, q = fm.gamma.shape
    se = np.full((B, A, q), np.nan)
    if q == 0 or spec['form'] != 'linear':
        return se
    st = M.UnitStats(unit, nU, w, X, Y)
    ybar, xbar, Wxx, Wxy = M._within(st.Sw, st.Sx, st.Sxx, st.Sy, st.Sxy)
    G, _ = M.normal_terms(ybar, Wxx, Wxy, fm.Z, 'linear')
    dx = X - xbar[unit]
    tile_of_unit = np.zeros(nU, np.int64)
    tile_of_unit[unit] = clusters
    cl_u, cl_idx = np.unique(tile_of_unit, return_inverse=True)
    phi = fm.phi(unit, X)
    for b in range(B):
        yb = ybar[unit, b]
        e = Y[:, b] - yb * phi[:, b]
        c = w * yb * e
        s_unit = np.stack([np.bincount(unit, c * dx[:, t], nU) for t in range(q)], 1)        # (nU, q)
        S = np.zeros((cl_u.size, A, q))
        for a in range(A):
            za = fm.Z[:, a]
            for t in range(q):
                S[:, a, t] = np.bincount(cl_idx, za * s_unit[:, t], cl_u.size)
        S = S.reshape(cl_u.size, A * q)
        meat = S.T @ S
        Gi = np.linalg.pinv(G[b])
        se[b] = np.sqrt(np.maximum(np.diag(Gi @ meat @ Gi), 0)).reshape(A, q)
    return se


def virtual_view_features(loc: np.ndarray, unit: np.ndarray, nU: int, d_view: np.ndarray, sunvis_pts: np.ndarray,
                          windows_m: dict, grid_m: float = 0.05, vis_tol_m: float = 0.5) -> tuple[np.ndarray, dict]:
    """
    正射（平行光线）虚拟观测方向 d_view（目标 → 传感器）下，每个单元的可见性与各窗口的足迹受光比例。
    可见：单元内至少一个点沿 d_view 的埋深 ≤ vis_tol_m。足迹：以单元可见点在垂直于 d_view 的平面上的
    平均位置为中心、边长 windows_m[名称] 的正方形；受光比例 = 足迹内各格网最上层点的太阳可见度的平均。
    """
    import cv2
    from opf_hsi.illumination import _frame, burial_depth
    dep = np.maximum(burial_depth(loc, d_view, grid_m=0.10, dilate=1) - 0.10, 0.0)   # 与太阳可见度相同的离散化容差
    e1, e2, d = _frame(d_view)
    P = loc.astype(np.float64)
    a = P @ e1
    b = P @ e2
    h = P @ d
    ia = np.floor((a - a.min()) / grid_m).astype(np.int64)
    ib = np.floor((b - b.min()) / grid_m).astype(np.int64)
    na, nb = int(ia.max()) + 1, int(ib.max()) + 1
    cell = ia * nb + ib
    order = np.lexsort((-h, cell))
    cs = cell[order]
    first = np.r_[True, cs[1:] != cs[:-1]]
    top = order[first]
    val = np.zeros(na * nb)
    cnt = np.zeros(na * nb)
    val[cell[top]] = sunvis_pts[top]
    cnt[cell[top]] = 1.0
    Iv = cv2.integral(val.reshape(na, nb))
    Ic = cv2.integral(cnt.reshape(na, nb))
    vis_pt = dep <= vis_tol_m
    uv = unit[vis_pt]
    n_vis = np.bincount(uv, minlength=nU)
    ca = np.bincount(uv, (a[vis_pt] - a.min()) / grid_m, nU) / np.maximum(n_vis, 1)
    cb = np.bincount(uv, (b[vis_pt] - b.min()) / grid_m, nU) / np.maximum(n_vis, 1)

    def box(I, x, y, r):
        H1, W1 = I.shape

        def F(xx, yy):
            xx = np.clip(xx, 0, H1 - 1.000001)
            yy = np.clip(yy, 0, W1 - 1.000001)
            x0 = np.floor(xx).astype(np.int64)
            y0 = np.floor(yy).astype(np.int64)
            fx, fy = xx - x0, yy - y0
            return (I[x0, y0] * (1 - fx) * (1 - fy) + I[x0 + 1, y0] * fx * (1 - fy)
                    + I[x0, y0 + 1] * (1 - fx) * fy + I[x0 + 1, y0 + 1] * fx * fy)
        # 格网单元 ia 覆盖连续坐标 [ia, ia+1)，积分图 I[x, y] = 前 x 行、前 y 列之和，因此直接在 (中心 ± r) 处插值
        return F(x + r, y + r) - F(x - r, y + r) - F(x + r, y - r) + F(x - r, y - r)

    out = {}
    for name, wm in windows_m.items():
        r = max(0.5 * float(wm) / grid_m, 0.5)
        s_ = box(Iv, ca, cb, r)
        c_ = box(Ic, ca, cb, r)
        out[name] = np.clip(np.where((n_vis > 0) & (c_ > 0), s_ / np.maximum(c_, 1e-9), np.nan), 0, 1)
    return n_vis > 0, out


def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 方向反射重建')
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', default=None, help='默认取reconstruction.model；final=PDR；PDR写入独立子目录')
    args = ap.parse_args()
    cfg, out_dir, log, t0 = setup(args.config, 'reconstruction', 'reconstruct', models=[args.model])
    rc = cfg.get('reconstruction', {}) or {}
    spec = M.get_spec(args.model or rc.get('model', 'final'))
    if rc.get('irradiance_normalization') is not None:          # null（默认）：按模型配置
        spec['irradiance'] = bool(rc['irradiance_normalization'])
    ps, fv = clear_thresholds(cfg)
    obs_dir = Path(cfg['dirs']['observations'])
    data = load_observations(obs_dir, clear_only=True, min_p_self=ps, min_f_valid=fv, log=log)
    rep, index_pairs = report_bands(data, cfg)
    nU = int(data.units['n_points'].size)
    B = len(data.band_names)
    sza = data.meta['_sza']
    saa = data.meta['_saa']
    ref_sza = M.reference_sza(sza)
    k_ref = int(np.argmin(np.abs(sza - ref_sza)))
    log(f'清晰观测 {data.n} 条，单元 {np.unique(data["unit"]).size} 个；模型 {spec["name"]}；'
        f'参考太阳位置：{data.scenes[k_ref]}（天顶角 {sza[k_ref]:.2f}°，格网方位角 {saa[k_ref]:.2f}°）')

    # ---------- 拟合 ----------
    t = time.time()
    fm = M.fit(data, spec)
    X = M.design(data.cols, spec, data.units, sza, saa)
    irr = M.irr_factors(data, spec)
    Yn = data['y'].astype(np.float64) * (irr if irr is not None else 1.0)
    se = cluster_se(data, spec, fm, X, Yn, data['w'].astype(np.float64), data.units['tile_id'][data['unit']])
    terms = spec['terms']
    strata = M.modifier_names(spec)          # 光照类别（或 all）+ 连续调节变量
    coef = {}
    for b, nm in enumerate(data.band_names):
        coef[nm] = {}
        for si, sn in enumerate(strata):
            coef[nm][sn] = {t_: {'beta': float(fm.gamma[b, si, j]), 'se_cluster': float(se[b, si, j])}
                            for j, t_ in enumerate(terms)}
    log(f'模型拟合完成（{time.time() - t:.0f}s）')

    # ---------- 场景亮度因子：观测 vs 模型 ----------
    unit = data['unit']
    k = data['k'].astype(np.int64)
    w = data['w'].astype(np.float64)
    fit_pred = fm.predict(unit, X, None)                  # 归一化尺度
    lvl = fm.level[unit]
    sc_rows = []
    for kk, sid in enumerate(data.scenes):
        s = k == kk
        if s.sum() < 100:
            continue
        row = {'scene_id': sid, 'datetime_local': data.meta['solar'][sid].get('datetime_local'),
               'solar_zenith_deg': float(sza[kk]), 'solar_azimuth_grid_deg': float(saa[kk]),
               'view_zenith_deg_median': float(np.median(data['vza'][s])),
               'relative_azimuth_deg_median': float(np.median(data['raa'][s])),
               'phase_angle_deg_median': float(np.degrees(np.arccos(np.median(data['cos_phase'][s])))),
               'f_sun_mean': float(np.mean(data['f_sun'][s])), 'n_obs': int(s.sum())}
        for b in dict.fromkeys(rep + [j for pair in index_pairs.values() for j in pair]):
            nm = data.band_names[b]
            row[f'irr_factor_{nm}'] = float(irr[s][0, b]) if irr is not None else 1.0
            row[f'scene_factor_obs_{nm}'] = float(np.sum(w[s] * Yn[s, b]) / np.sum(w[s] * lvl[s, b]))
            row[f'scene_factor_model_{nm}'] = float(np.sum(w[s] * fit_pred[s, b]) / np.sum(w[s] * lvl[s, b]))
        sc_rows.append(row)
    sc = pd.DataFrame(sc_rows)
    write_csv(sc, out_dir / 'scene_table.csv')
    r2_scene = {}
    for b in rep:
        nm = data.band_names[b]
        o, m_ = np.log(sc[f'scene_factor_obs_{nm}']), np.log(sc[f'scene_factor_model_{nm}'])
        r2_scene[nm] = float(1 - np.sum((o - m_) ** 2) / np.sum((o - o.mean()) ** 2))

    # ---------- 虚拟观测方向 ----------
    t = time.time()
    with np.load(obs_dir / 'points.npz') as z:
        xyz = z['xyz']
        punit = z['unit'].astype(np.int64)
        pfields = {kk_: z[kk_] for kk_ in ('sun_visibility', 'sky_view_factor', 'illumination_class',
                                            'depth_below_canopy_m', 'height_above_ground_m')}
    origin = np.asarray(data.meta['origin_xyz'], dtype=np.float64)
    loc = (xyz - origin[None, :]).astype(np.float32)
    from opf_hsi.illumination import burial_depth, visibility
    ic = (cfg.get('fusion', {}) or {}).get('illumination', {}) or {}
    s_ref = np.asarray(data.meta['solar'][data.scenes[k_ref]]['sun_dir_xyz'], dtype=np.float64)
    sunvis_ref = visibility(burial_depth(loc, s_ref, float(ic.get('grid_m', 0.10)), int(ic.get('dilate_cells', 1))),
                            float(ic.get('tau_sun_m', 0.5)), float(ic.get('depth_tolerance_m', 0.10)))
    views = rc.get('virtual_views') or [{'name': 'nadir', 'view_zenith_deg': 0, 'sensor_azimuth_deg': 0}]
    vv_out = {}
    n_tr = np.bincount(unit, minlength=nU)
    min_views = int(rc.get('min_views', 3))
    have = n_tr >= min_views
    strata_u = M.unit_strata(data.units, spec.get('strata'))
    s_sup = float(data.meta['support_m'])
    wm = data.meta.get('windows_m') or {'small': 0.4 * s_sup, 'mid': 2.0 * s_sup, 'ctx': s_sup + 0.75}
    win = {'f_sun': s_sup, 'f_sun_small': float(wm['small']), 'f_sun_mid': float(wm['mid']), 'f_sun_ctx': float(wm['ctx'])}
    need_w = {k_: v_ for k_, v_ in win.items() if k_ == 'f_sun' or k_ in spec['terms']}
    for v in views:
        az = v.get('sensor_azimuth_deg', 0)
        if az == 'solar':
            az = float(saa[k_ref])
        elif az == 'antisolar':
            az = float(saa[k_ref]) + 180.0
        th, ph = np.radians(float(v['view_zenith_deg'])), np.radians(float(az))
        dv = np.array([np.sin(th) * np.sin(ph), np.sin(th) * np.cos(ph), np.cos(th)])
        visible, fs_v = virtual_view_features(loc, punit, nU, dv, sunvis_ref, need_w)
        f_sun_v = fs_v['f_sun']
        cos_g = float(dv @ s_ref)
        ctx = {k_: np.nan_to_num(v_, nan=0.0) for k_, v_ in fs_v.items() if k_ != 'f_sun'}
        cols_v = {**ctx, 'f_sun': np.nan_to_num(f_sun_v, nan=0.0), 'cos_phase': np.full(nU, cos_g), 'mu_v': np.full(nU, dv[2]),
                  'vx': np.full(nU, dv[0]), 'vy': np.full(nU, dv[1]), 'vz': np.full(nU, dv[2]),
                  'vza': np.full(nU, float(v['view_zenith_deg'])),
                  'raa': np.full(nU, ((float(az) - saa[k_ref] + 180) % 360) - 180), 'k': np.full(nU, k_ref),
                  'unit': np.arange(nU), 'svf_fp': np.asarray(data.units['sky_view_factor'], dtype=np.float64),
                  'p_back': np.zeros(nU), 'p_fore': np.zeros(nU), 'off_axis_deg': np.zeros(nU)}
        add_view_terms(cols_v, data.units, np.arange(nU))
        ctx.update({k_: cols_v[k_] for k_ in ('cos_vn', 'cos_v_top') if k_ in cols_v})
        Xv = M.design(cols_v, spec, data.units, sza, saa)
        pred = fm.predict(np.arange(nU), Xv, None)
        ar = spec.get('angular_residual')
        if ar:
            # 单元局部各向异性：该单元全部观测相对全局模型的残差，在观测方向域上插值到虚拟方向（与 LOVO 中的做法相同）
            if 'Rm_' not in locals():
                Rm_ = M.dense_index(data)
                fit_o = (fm.predict(unit, X, None)).astype(np.float32)          # 全局拟合（辐照度归一化尺度）
                Yn32 = Yn.astype(np.float32)
                Vo = np.column_stack([data['vx'], data['vy'], data['vz']]).astype(np.float32)
                w32 = data['w'].astype(np.float32)
                Gph = M.phase_angles(data) if M.needs_phase(ar) else None      # 相位角各向异性距离时才需要
                Dobs = M.drift_arrays(data.cols, ar)                           # 外部漂移变量（训练视角）
            Dvv = M.drift_arrays(cols_v, ar) if Dobs is not None else None     # 外部漂移变量（虚拟方向）
            pv = pred.copy()
            for c0 in range(0, nU, 50_000):
                uu = np.arange(c0, min(nU, c0 + 50_000))
                rows = Rm_[uu]
                has = rows >= 0
                if not has.any():
                    continue
                r_ = np.where(has, rows, 0)
                Vtr = Vo[r_]
                ang = np.arccos(np.clip(Vtr @ dv.astype(np.float32), -1.0, 1.0)).astype(np.float32)
                ww = np.where(has, w32[r_], 0.0).astype(np.float32)
                corr = M.apply_local(pred[uu], Yn32[r_], fit_o[r_], ang, ww, has, Vtr, ar, None,
                                     Gph[r_] if Gph is not None else None,
                                     np.full(uu.size, np.arccos(np.clip(cos_g, -1.0, 1.0)), np.float32) if Gph is not None else None,
                                     Dobs[r_] if Dobs is not None else None, Dvv[uu] if Dvv is not None else None)
                okc = has.any(1) & np.all(np.isfinite(corr), 1)      # 退化单元（局部修正非有限）用全局预测
                pv[uu] = np.where(okc[:, None], corr, pred[uu])
            pred = pv
        ok = visible & have & np.isfinite(f_sun_v)
        pred[~ok] = np.nan
        vv_out[v['name']] = {'pred': pred.astype(np.float32), 'visible': visible, 'f_sun': f_sun_v.astype(np.float32),
                             'ctx': {kk_: vv_[...] for kk_, vv_ in ctx.items()},
                             'phase_angle_deg': float(np.degrees(np.arccos(np.clip(cos_g, -1, 1)))),
                             'view_zenith_deg': float(v['view_zenith_deg']), 'sensor_azimuth_deg': float(az) % 360}
        log(f'虚拟视角 {v["name"]}（θv={v["view_zenith_deg"]}°，方位 {float(az) % 360:.1f}°，相位角 '
            f'{vv_out[v["name"]]["phase_angle_deg"]:.1f}°）：可见单元 {int(ok.sum())}')
    np.savez(out_dir / 'virtual_views.npz', band_names=np.array(data.band_names),
             **{f'{n}__pred': d['pred'] for n, d in vv_out.items()},
             **{f'{n}__visible': d['visible'] for n, d in vv_out.items()},
             **{f'{n}__f_sun': d['f_sun'] for n, d in vv_out.items()},
             level=fm.level.astype(np.float32), n_clear_views=n_tr.astype(np.int16))
    log(f'虚拟视角完成（{time.time() - t:.0f}s）')

    # ---------- 角度归一化的应用指标 ----------
    nadir = vv_out.get('nadir')
    app = {}
    if nadir is not None:
        Xn = M.design({**{kk_: vv_[unit] for kk_, vv_ in nadir['ctx'].items()},
                       'f_sun': np.nan_to_num(nadir['f_sun'], nan=0.0)[unit], 'cos_phase': np.full(data.n, float(np.cos(np.radians(nadir['phase_angle_deg'])))),
                       'mu_v': np.ones(data.n), 'vza': np.zeros(data.n), 'raa': np.zeros(data.n), 'k': np.full(data.n, k_ref),
                       'unit': unit, 'svf_fp': data['svf_fp'], 'p_back': np.zeros(data.n), 'p_fore': np.zeros(data.n),
                       'off_axis_deg': np.zeros(data.n)}, spec, data.units, sza, saa)
        phi_o = fm.phi(unit, X)
        phi_n = fm.phi(unit, Xn)
        Ynorm = Yn * phi_n / np.where(np.abs(phi_o) > 0.05, phi_o, np.nan)
        sel_u = (n_tr >= 5) & nadir['visible'] & np.isfinite(nadir['f_sun'])
        so = sel_u[unit]

        def cv_per_unit(Z, b):
            z = Z[so, b]
            u_ = unit[so]
            ok_ = np.isfinite(z)
            z, u_ = z[ok_], u_[ok_]
            n_ = np.bincount(u_, minlength=nU)
            m1 = np.bincount(u_, z, nU) / np.maximum(n_, 1)
            m2 = np.bincount(u_, z * z, nU) / np.maximum(n_, 1)
            sd = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
            good = n_ >= 5
            return sd[good], m1[good]
        for b in rep:
            nm = data.band_names[b]
            sd_r, m_r = cv_per_unit(Yn, b)
            sd_n, m_n = cv_per_unit(Ynorm, b)
            app[nm] = {'median_within_unit_CV_raw': float(np.median(sd_r / np.maximum(m_r, 1e-9))),
                       'median_within_unit_CV_normalized': float(np.median(sd_n / np.maximum(m_n, 1e-9))),
                       'between_unit_SD_of_mean': float(np.std(m_r)), 'median_within_unit_SD_raw': float(np.median(sd_r)),
                       'median_within_unit_SD_normalized': float(np.median(sd_n))}
        for name, (jr, jn) in index_pairs.items():
            for lab, Z in (('raw', Yn), ('normalized', Ynorm)):
                with np.errstate(divide='ignore', invalid='ignore'):
                    v_ = (Z[:, jn] - Z[:, jr]) / (Z[:, jn] + Z[:, jr])
                v_[~np.isfinite(v_)] = np.nan
                z = v_[so]
                u_ = unit[so]
                ok_ = np.isfinite(z)
                n_ = np.bincount(u_[ok_], minlength=nU)
                m1 = np.bincount(u_[ok_], z[ok_], nU) / np.maximum(n_, 1)
                m2 = np.bincount(u_[ok_], z[ok_] ** 2, nU) / np.maximum(n_, 1)
                sd = np.sqrt(np.maximum(m2 - m1 ** 2, 0))[n_ >= 5]
                app.setdefault(name, {})[f'median_within_unit_SD_{lab}'] = float(np.median(sd))
                app[name][f'between_unit_SD_{lab}'] = float(np.std(m1[n_ >= 5]))
            a_ = app[name]
            a_['signal_to_view_noise_raw'] = a_['between_unit_SD_raw'] / max(a_['median_within_unit_SD_raw'], 1e-9)
            a_['signal_to_view_noise_normalized'] = a_['between_unit_SD_normalized'] / max(a_['median_within_unit_SD_normalized'], 1e-9)
        app['_units'] = int(sel_u.sum())
        app['_definition'] = ('每个单元的观测按模型的各向异性比值换算到天底参考几何：y_norm = y·N_k·Φ(x_nadir)/Φ(x_o)；'
                              '比较换算前后的跨视角变异（同一单元）与单元之间的差异')
        save_json(app, out_dir / 'application_metrics.json')

    # ---------- 大气诊断 ----------
    atm = {'model': {}, 'empirical_dark_object': {}}
    wl = np.asarray(data.wavelengths)
    for aod in (0.1, 0.3, 0.5):
        T0, r0 = path_terms(wl, ref_sza, 1.0, np.cos(np.radians(ref_sza)), 140.0, aod550=aod)
        T1, r1 = path_terms(wl, ref_sza, np.cos(np.radians(49)), np.cos(np.radians(70)), 140.0, aod550=aod)
        atm['model'][f'AOD550={aod}'] = {nm: {'T_nadir': float(T0[j]), 'path_rho_nadir': float(r0[j]),
                                              'T_49deg_forward': float(T1[j]), 'path_rho_49deg_forward': float(r1[j])}
                                         for j, nm in enumerate(data.band_names)}
    shaded = (data.units['sun_visibility'][unit] < 0.05) & (data.units['sky_view_factor'][unit] < 0.1)
    rows_dk = []
    for kk, sid in enumerate(data.scenes):
        s = shaded & (k == kk)
        if s.sum() < 500:
            continue
        rows_dk.append([np.median(1.0 / np.clip(data['mu_v'][s], 0.2, 1))] + [np.percentile(data['y'][s, b], 1) for b in range(B)])
    if len(rows_dk) > 5:
        Dk = np.asarray(rows_dk)
        for j, nm in enumerate(data.band_names):
            A_ = np.column_stack([np.ones(len(Dk)), Dk[:, 0]])
            c_ = np.linalg.lstsq(A_, Dk[:, j + 1], rcond=None)[0]
            atm['empirical_dark_object'][nm] = {'p1_reflectance_median': float(np.median(Dk[:, j + 1])),
                                                'slope_per_unit_airmass': float(c_[1]), 'intercept': float(c_[0])}
        atm['empirical_dark_object']['_scenes'] = len(rows_dk)
        atm['empirical_dark_object']['_definition'] = ('深阴影单元（太阳可见度 < 0.05 且 SVF < 0.1）每景反射率的 1% 分位数，'
                                                       '对该景中位大气质量 1/cosθv 回归；斜率 > 0 表示存在随路径增加的程辐射')
    save_json(atm, out_dir / 'atmosphere_diagnostics.json')

    # ---------- 点云产品 ----------
    t = time.time()
    fields = {}
    for n, d in vv_out.items():
        P = d['pred']
        if n == 'nadir':
            for b, nm in enumerate(data.band_names):
                fields[f'{nm}_nadir'] = P[punit, b]
        for name, (jr, jn) in index_pairs.items():
            with np.errstate(divide='ignore', invalid='ignore'):
                ndv = (P[:, jn] - P[:, jr]) / (P[:, jn] + P[:, jr])
            fields[f'{name}_{n}'] = ndv[punit].astype(np.float32)
    lv = np.where(have[:, None], fm.level, np.nan)
    for b, nm in enumerate(data.band_names):
        fields[f'{nm}_mean'] = lv[punit, b].astype(np.float32)
    fields['n_clear_views'] = n_tr[punit].astype(np.int16)
    if nadir is not None:
        fields['nadir_visible'] = nadir['visible'][punit].astype(np.uint8)
    fields.update({kk_: v_ for kk_, v_ in pfields.items()})
    from opf_hsi.pcio import check_writer, write_points
    fmt = check_writer(str(rc.get('output_format', 'laz')))
    rgb = np.zeros((punit.size, 3), np.uint8)
    for c_, target in enumerate((650.0, 550.0, 450.0)):
        j = int(np.argmin(np.abs(wl - target)))
        x_ = fields[f'{data.band_names[j]}_mean']
        fin = np.isfinite(x_)
        if fin.any():
            lo, hi = np.percentile(x_[fin], [2, 98])
            rgb[fin, c_] = np.clip((x_[fin] - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    out_pc = write_points(out_dir / f'hdrf_{cfg["project"]["pointcloud_stem"]}.{fmt}', xyz, fields, rgb=rgb, fmt=fmt)
    log(f'点云产品 {out_pc}（{time.time() - t:.0f}s）')

    summary = {
        'model': spec, 'reference_scene': data.scenes[k_ref], 'reference_solar_zenith_deg': float(sza[k_ref]),
        'reference_solar_azimuth_grid_deg': float(saa[k_ref]), 'n_obs_clear': int(data.n),
        'n_units_with_min_views': int(have.sum()), 'min_views': min_views,
        'coefficients': coef, 'scene_factor_R2_log': r2_scene,
        'virtual_views': {n: {kk_: d[kk_] for kk_ in ('phase_angle_deg', 'view_zenith_deg', 'sensor_azimuth_deg')} |
                          {'units_visible_with_values': int(np.isfinite(d['pred'][:, 0]).sum())} for n, d in vv_out.items()},
        'application': app, 'output_pointcloud': str(out_pc), 'runtime_s': float(time.time() - t0),
        'quantity': 'footprint-averaged apparent HDRF (white-reference reflectance factor)'
                    + (', irradiance-normalised to the reference solar position' if spec.get('irradiance') else ''),
    }
    save_json({'model': spec, 'terms': terms, 'strata': strata, 'coefficients': coef,
               'reference_scene': data.scenes[k_ref], 'reference_solar_zenith_deg': float(sza[k_ref]),
               'hot_width': spec.get('hot_width')}, out_dir / 'model_coefficients.json')
    save_json(summary, out_dir / 'reconstruction_summary.json')
    log(f'场景亮度因子（模型 vs 观测，log 空间 R2）：' + '  '.join(f'{kk_}:{v_:.3f}' for kk_, v_ in r2_scene.items()))
    if app:
        for kk_, v_ in app.items():
            if isinstance(v_, dict) and 'median_within_unit_CV_raw' in v_:
                log(f'  {kk_}: 单元跨视角 CV {v_["median_within_unit_CV_raw"]:.3f} → 归一化后 {v_["median_within_unit_CV_normalized"]:.3f}')
        for name in index_pairs:
            a_ = app[name]
            log(f'  {name}: 单元跨视角 SD {a_["median_within_unit_SD_raw"]:.4f} → {a_["median_within_unit_SD_normalized"]:.4f}；'
                f'单元间 SD {a_["between_unit_SD_raw"]:.4f} → {a_["between_unit_SD_normalized"]:.4f}')
    log(f'完成 → {out_dir}（{time.time() - t0:.0f}s）')


if __name__ == '__main__':
    main()
