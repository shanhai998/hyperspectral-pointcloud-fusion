# -*- coding: utf-8 -*-
"""
01_prepare_scenes.py —— 场景清单、初始位姿与逐景太阳几何（hpf_v1 融合第 1 步，基于 hpf_v4）
=====================================================================================

读取高光谱数据目录下的 ENVI 数据（*_REF.hdr + 数据文件）和观测（位姿）表，按名称对应；把相机位置投影到
点云坐标系并构造初始相机姿态（只作 02 步配准的初值）。

hpf_v1 新增：
  * 逐景拍摄时间：观测表没有 GPS 时间时，从 hdr 的 description（Date/Time）读取相机时钟，再用一个参考景的
    真实拍摄时间（solar_geometry.hdr_clock_reference）改正固定钟差。
  * 太阳方位角换到点云格网坐标（加子午线收敛角 γ，本区 γ ≈ −0.48°），sun_dir_xyz 为格网坐标中“目标→太阳”单位向量。

输出：
  01_scenes/scene_table.csv   每景一行：数据文件、观测记录、GNSS 位置、观测角、拍摄时间、太阳几何、初始光轴
  01_scenes/scenes.json       第 2–4 步读取的完整信息（含 3×3 旋转矩阵、相机模型、局部坐标原点、子午线收敛角）
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from opf_hsi import progress
from opf_hsi.common import ensure_dir, load_config, load_json, resolve_project_path, save_json, start_log, write_csv
from opf_hsi.envi import parse_envi_hdr, wavelength_list_from_hdr
from opf_hsi.geometry import (build_camera_frame, build_observation_direction_vector, build_world_to_camera_matrix,
                              transform_lonlat_to_projected)
from opf_hsi.obs import find_envi_scenes, load_observations, match_observations
from opf_hsi.solar import solar_geometry
from opf_hsi.geometry import make_transformer, apply_post_ops


def log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================================
# 点云范围
# =============================================================================
def read_cloud_bbox(path: Path, max_points: int = 2_000_000) -> dict:
    """读取点云（抽样）求包围盒，用于 CRS 选择、局部坐标原点和几何目标中心。支持 ply/las/laz/pcd/csv/txt/npy。"""
    from opf_hsi.pcio import read_points
    xyz, _ = read_points(path)
    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
    if xyz.shape[0] == 0:
        raise SystemExit(f'点云 {path} 中没有有效点')
    if xyz.shape[0] > max_points:
        xyz = xyz[np.linspace(0, xyz.shape[0] - 1, max_points).astype(np.int64)]
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cx, cy = float(np.median(x)), float(np.median(y))
    near = np.hypot(x - cx, y - cy) < 15.0
    ztop = float(np.quantile(z[near], 0.95)) if near.sum() > 100 else float(np.quantile(z, 0.9))
    return {'xmin': float(x.min()), 'xmax': float(x.max()), 'ymin': float(y.min()), 'ymax': float(y.max()),
            'zmin': float(np.quantile(z, 0.01)), 'zmax': float(np.quantile(z, 0.999)),
            'zmed': float(np.median(z)), 'xmed': cx, 'ymed': cy, 'ztop_center': ztop,
            'n_points_sampled': int(x.size)}


# =============================================================================
# 坐标：经纬度 → 点云坐标系
# =============================================================================
def _dynamic_crs_candidates(lon: float, lat: float) -> list[dict]:
    out = []
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    out.append({'name': f'wgs84_utm{zone}{"n" if lat >= 0 else "s"}', 'src_crs': 'EPSG:4326',
                'dst_crs': f'EPSG:{(32600 if lat >= 0 else 32700) + zone}', 'post_ops': {}})
    cm3 = int(round(lon / 3.0)) * 3
    if 75 <= cm3 <= 135:
        out.append({'name': f'cgcs2000_3deg_cm{cm3}', 'src_crs': 'EPSG:4326', 'dst_crs': f'EPSG:{4534 + (cm3 - 75) // 3}',
                    'post_ops': {}})
    cm6 = 6 * int(math.floor(lon / 6.0)) + 3
    if 75 <= cm6 <= 135:
        out.append({'name': f'cgcs2000_6deg_cm{cm6}', 'src_crs': 'EPSG:4326', 'dst_crs': f'EPSG:{4502 + (cm6 - 75) // 6}',
                    'post_ops': {}})
    return out


def choose_crs(cfg: dict, lon: np.ndarray, lat: np.ndarray, bbox: dict) -> tuple[dict, float]:
    crs_cfg = cfg.get('crs', {}) or {}
    cand_path = resolve_project_path(cfg, crs_cfg.get('candidate_file', 'config/crs_candidates.json'))
    candidates = load_json(cand_path)['candidates'] if cand_path.exists() else []
    forced = str(crs_cfg.get('force_candidate_name', '') or '').strip()
    cx, cy = bbox['xmed'], bbox['ymed']
    if forced:
        for c in candidates:
            if c['name'] == forced:
                x, y = transform_lonlat_to_projected(lon, lat, c['src_crs'], c['dst_crs'], c.get('post_ops', {}))
                return c, float(np.nanmedian(np.hypot(x - cx, y - cy)))
        raise ValueError(f'crs.force_candidate_name={forced} 不在 {cand_path} 中')
    candidates = list(candidates) + _dynamic_crs_candidates(float(np.nanmedian(lon)), float(np.nanmedian(lat)))
    best, best_d = None, np.inf
    for c in candidates:
        try:
            x, y = transform_lonlat_to_projected(lon, lat, c['src_crs'], c['dst_crs'], c.get('post_ops', {}))
        except Exception:  # noqa: BLE001
            continue
        d = float(np.nanmedian(np.hypot(x - cx, y - cy)))
        if np.isfinite(d) and d < best_d:
            best, best_d = c, d
    if best is None:
        raise RuntimeError('没有可用的坐标系候选')
    return best, best_d


def projected_positions(x: np.ndarray, y: np.ndarray, bbox: dict) -> tuple[np.ndarray, np.ndarray, str, float]:
    """观测表中已是投影坐标：在“原样 / 去掉带号 / 交换 xy”中选与点云最接近的一种。"""
    cx, cy = bbox['xmed'], bbox['ymed']
    variants = []
    for swap in (False, True):
        a, b = (y, x) if swap else (x, y)
        variants.append((a, b, '交换 xy' if swap else '原样'))
        if np.nanmedian(np.abs(a)) > 1e7:
            variants.append((a - np.floor(a / 1e6) * 1e6, b, ('交换 xy、' if swap else '') + 'X 去掉带号'))
    best = min(variants, key=lambda v: float(np.nanmedian(np.hypot(v[0] - cx, v[1] - cy))))
    return best[0], best[1], best[2], float(np.nanmedian(np.hypot(best[0] - cx, best[1] - cy)))


# =============================================================================
# 初始光轴：表中角度的约定检验与几何回退
# =============================================================================
def ray_convergence(P: np.ndarray, D: np.ndarray) -> dict:
    """各景光轴（射线 P + t·D）最接近的公共点 X 与角度残差。"""
    I = np.eye(3)
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in zip(P, D):
        M = I - np.outer(d, d)
        A += M
        b += M @ p
    ev = np.linalg.eigvalsh(A)
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    v = X[None, :] - P
    dist = np.linalg.norm(v, axis=1)
    cosang = np.einsum('ij,ij->i', v, D) / np.maximum(dist, 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return {'X': X, 'ang': ang, 'median_deg': float(np.median(ang)), 'p90_deg': float(np.percentile(ang, 90)),
            'min_eig_rel': float(ev[0] / max(1e-9, len(P))), 'front': float(np.mean(cosang > 0))}


def sphere_fit(P: np.ndarray) -> tuple[np.ndarray, float, float]:
    A = np.column_stack([2 * P, np.ones(len(P))])
    f = np.sum(P ** 2, axis=1)
    sol = np.linalg.lstsq(A, f, rcond=None)[0]
    c = sol[:3]
    r = float(np.sqrt(max(1e-9, sol[3] + c @ c)))
    rms = float(np.sqrt(np.mean((np.linalg.norm(P - c, axis=1) - r) ** 2)))
    return c, r, rms


def choose_view_directions(P: np.ndarray, az: np.ndarray, zen: np.ndarray, bbox: dict, cam: dict) -> tuple[np.ndarray, dict]:
    margin = max(30.0, 0.25 * math.hypot(bbox['xmax'] - bbox['xmin'], bbox['ymax'] - bbox['ymin']))

    def _inside(X):
        return (bbox['xmin'] - margin <= X[0] <= bbox['xmax'] + margin and
                bbox['ymin'] - margin <= X[1] <= bbox['ymax'] + margin and X[2] < float(np.median(P[:, 2])) - 5.0)

    tried = []
    if np.all(np.isfinite(az)) and np.all(np.isfinite(zen)) and len(P) >= 3:
        az_ref = str(cam.get('azimuth_reference', 'north_cw'))
        for shift, sname in ((0.0, '方位角为相机看向的方向'), (180.0, '方位角为相机所在方位（目标→相机）')):
            for zmode, zname in (('nadir', '天顶角自铅垂向下'), ('elev', '天顶角为俯仰角')):
                zz = zen if zmode == 'nadir' else 90.0 - np.abs(zen)
                if np.any(zz < -1.0) or np.any(zz > 89.0):
                    continue
                D = np.array([build_observation_direction_vector(a + shift, z_, az_ref, 'from_nadir')
                              for a, z_ in zip(az, zz)])
                cv = ray_convergence(P, D)
                ok = (cv['median_deg'] < 4.0 and cv['p90_deg'] < 10.0 and cv['front'] > 0.9
                      and cv['min_eig_rel'] > 0.002 and _inside(cv['X']))
                tried.append({'name': f'{sname}，{zname}', 'D': D, 'cv': cv, 'ok': ok})
    good = [t for t in tried if t['ok']]
    if good:
        best = min(good, key=lambda t: t['cv']['median_deg'])
        return best['D'], {'mode': 'table', 'convention': best['name'], 'target_xyz': best['cv']['X'].tolist(),
                           'median_residual_deg': best['cv']['median_deg'], 'p90_residual_deg': best['cv']['p90_deg']}
    # ---- 回退：指向几何目标中心 ----
    T, how = None, ''
    if len(P) >= 6:
        c, r, rms = sphere_fit(P)
        el = np.degrees(np.arccos(np.clip((P[:, 2] - c[2]) / np.maximum(np.linalg.norm(P - c, axis=1), 1e-9), -1, 1)))
        if 20.0 <= r <= 2000.0 and rms < 0.05 * r and c[2] < P[:, 2].min() and np.ptp(el) > 15.0:
            Tc = np.array([c[0], c[1], c[2]])
            if _inside(Tc + np.array([0, 0, -1e-3])):
                T, how = Tc, f'相机位置的球面拟合中心（半径 {r:.0f} m，拟合残差 {rms:.1f} m）'
    if T is None:
        T = np.array([bbox['xmed'], bbox['ymed'], bbox['ztop_center']])
        how = '点云中心（中位平面位置、中心 15 m 内 95% 高度）'
    D = T[None, :] - P
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
    why = ('观测表中没有方位角/天顶角' if not tried else
           '表中角度按常见约定都不能汇聚到同一目标（最好的一种：' +
           min(tried, key=lambda t: t['cv']['median_deg'])['name'] +
           f'，中位残差 {min(t["cv"]["median_deg"] for t in tried):.1f}°）')
    return D, {'mode': 'geometric', 'reason': why, 'target': how, 'target_xyz': T.tolist()}



# =============================================================================
# 拍摄时间（hdr 相机时钟 + 钟差改正）与子午线收敛角
# =============================================================================
def hdr_camera_time(hdr_path: str) -> pd.Timestamp | None:
    """从 hdr 的 description 中读取相机时钟（Date: YYYY-MM-DD, Time: HH:MM:SS.fff），无则返回 None。"""
    import re
    try:
        txt = Path(hdr_path).read_bytes().decode('latin-1')
    except OSError:
        return None
    md = re.search(r'Date:\s*([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', txt)
    mt = re.search(r'Time:\s*([0-9]{1,2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?)', txt)
    if not md or not mt:
        return None
    ts = pd.to_datetime(f'{md.group(1)} {mt.group(1)}', errors='coerce')
    return None if pd.isna(ts) else ts


def resolve_scene_times(rows: list[dict], sol_cfg: dict) -> tuple[dict, dict]:
    """
    返回 ({scene_id: 本地时间字符串}, 说明)。优先级（time_source=auto）：
      观测表 GPS 时间（全部景都有时）→ hdr 相机时钟 + 钟差改正（需 hdr_clock_reference 或 hdr_clock_offset_s）
      → fixed_datetime_local → 无（不计算太阳方向）。
    """
    src = str(sol_cfg.get('time_source', 'auto') or 'auto').lower()
    have_table = all(bool(str(r.get('gps_time', '')).strip()) for r in rows)
    if src in ('auto', 'table') and have_table:
        return {r['scene_id']: str(r['gps_time']) for r in rows}, {'source': 'observation_table'}
    if src in ('auto', 'hdr'):
        cam_t = {r['scene_id']: hdr_camera_time(r['hdr_path']) for r in rows}
        if all(v is not None for v in cam_t.values()):
            offset = None
            ref = sol_cfg.get('hdr_clock_reference') or {}
            if sol_cfg.get('hdr_clock_offset_s') is not None:
                offset = pd.Timedelta(seconds=float(sol_cfg['hdr_clock_offset_s']))
            elif ref.get('scene_id') and ref.get('local_time') and ref['scene_id'] in cam_t:
                offset = cam_t[ref['scene_id']] - pd.Timestamp(str(ref['local_time']))
            if offset is not None:
                out = {sid: (t - offset).strftime('%Y-%m-%d %H:%M:%S.%f') for sid, t in cam_t.items()}
                ts = sorted(out.values())
                return out, {'source': 'hdr_camera_clock', 'clock_offset_s': float(offset.total_seconds()),
                             'reference': ref or None, 'first_local': ts[0], 'last_local': ts[-1]}
            if src == 'hdr':
                raise SystemExit('solar_geometry.time_source=hdr 需要 hdr_clock_reference 或 hdr_clock_offset_s')
    fixed = str(sol_cfg.get('fixed_datetime_local') or '').strip()
    if fixed:
        return {r['scene_id']: fixed for r in rows}, {'source': 'fixed_datetime_local', 'value': fixed}
    return {r['scene_id']: '' for r in rows}, {'source': 'none'}


def meridian_convergence_deg(lon: float, lat: float, crs: dict) -> float:
    """格网坐标中真北方向的方位角 γ（度，自格网北顺时针）。真方位角 A 在格网中为 A + γ。"""
    if not crs.get('dst_crs'):
        return 0.0
    t = make_transformer(crs['src_crs'], crs['dst_crs'])
    x0, y0 = t.transform(lon, lat)
    x1, y1 = t.transform(lon, lat + 0.01)
    (x0, x1), (y0, y1) = apply_post_ops(np.array([x0, x1]), np.array([y0, y1]), crs.get('post_ops', {}))
    return float(np.degrees(np.arctan2(x1 - x0, y1 - y0)))


# =============================================================================
# 主流程
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 融合第 1 步：场景清单、初始位姿与太阳几何')
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    out_dir = ensure_dir(cfg['dirs']['scenes'])
    start_log(cfg, '01_prepare_scenes')
    log(f'[01] 输出目录：{cfg["project"]["output_root"]}')
    progress.phase('01.scan', '读取高光谱数据与观测表', 4)

    paths = cfg['paths']
    # ---------- ENVI 清单 ----------
    items = find_envi_scenes(paths['ref_root'])
    if not items:
        raise SystemExit(f'在 {paths["ref_root"]} 中没有找到 ENVI 高光谱数据（*.hdr 及配套数据文件）')
    inv = {}
    for it in items:
        hdr = parse_envi_hdr(it['hdr_path'])
        wl = wavelength_list_from_hdr(hdr)
        inv[it['scene_id']] = dict(it, **{
            'samples': int(hdr['samples']), 'lines': int(hdr['lines']), 'bands': int(hdr['bands']),
            'data_type': int(hdr['data type']), 'interleave': str(hdr.get('interleave', 'bsq')).strip().lower(),
            'byte_order': int(hdr.get('byte order', 0)), 'header_offset': int(hdr.get('header offset', 0)),
            'reflectance_scale_factor': float(hdr.get('reflectance scale factor', 1.0)),
            'wavelengths': [float(w) for w in wl],
        })
    log(f'[01] 高光谱数据 {len(inv)} 景（{paths["ref_root"]}）')
    progress.tick()

    # ---------- 观测表 ----------
    src = paths.get('observation_source') or paths.get('brdf_excel')
    if not src:
        raise SystemExit('没有指定观测数据（paths.observation_source）')
    mode = str(paths.get('observation_mode') or 'auto').lower()
    obs = load_observations(src, mode={'single': 'file', 'file': 'file', 'multi': 'dir', 'dir': 'dir'}.get(mode, 'auto'),
                            log=log)
    if paths.get('bref_excel') and Path(str(paths['bref_excel'])).is_file() and mode in ('auto', 'file', 'single') \
            and not obs['gps_time'].astype(str).str.len().gt(0).any():
        try:   # 旧配置：BRDF 表没有 GPS 时间时，从 BREF 表补时间
            extra = load_observations(paths['bref_excel'], mode='file', log=lambda *_: None)
            extra = extra[extra['gps_time'].astype(str).str.len() > 0]
            obs = pd.concat([obs, extra.assign(x=np.nan)], ignore_index=True)
        except Exception:  # noqa: BLE001
            pass
    match = match_observations(obs, list(inv.values()), log=log)
    progress.tick()

    excl = {str(s) for s in ((cfg.get('scenes', {}) or {}).get('exclude_scene_ids', []) or [])}
    rows, skipped = [], []
    for sid, info in sorted(inv.items()):
        if sid in excl:
            skipped.append((sid, 'excluded_by_config'))
            continue
        idxs = [i for i in match.get(sid, []) if np.isfinite(obs.at[i, 'x'])]
        if not idxs:
            skipped.append((sid, 'no_observation'))
            continue
        b = obs.loc[idxs[0]]
        t_raw = next((str(obs.at[i, 'gps_time']) for i in match.get(sid, []) if str(obs.at[i, 'gps_time']).strip()), '')
        rows.append(dict(info, obs_label=str(b['label']), obs_file=Path(str(b['source_file'])).name, obs_row=int(b['row']),
                         cam_x_raw=float(b['x']), cam_y_raw=float(b['y']), cam_alt=float(b['z']),
                         table_azimuth_deg=float(b['azimuth']), table_zenith_deg=float(b['zenith']), gps_time=t_raw))
    if skipped:
        log(f'[01] 跳过 {len(skipped)} 景（没有观测记录或被排除）：{[s for s, _ in skipped][:12]}'
            f'{" ..." if len(skipped) > 12 else ""}')
    if len(rows) < 3:
        raise SystemExit(f'只有 {len(rows)} 景同时具备高光谱数据与观测记录，无法配准。请检查观测表的 #Label 是否含有高光谱数据的文件名。')

    # ---------- 点云范围（配准点云）与坐标 ----------
    reg_cloud = Path(str(paths.get('registration_pointcloud_ply') or paths['pointcloud_ply']))
    bbox = read_cloud_bbox(reg_cloud)
    xr = np.array([r['cam_x_raw'] for r in rows])
    yr = np.array([r['cam_y_raw'] for r in rows])
    is_lonlat = bool(np.all(np.abs(xr) <= 180.0) and np.all(np.abs(yr) <= 90.0))
    if is_lonlat:
        crs, dmed = choose_crs(cfg, xr, yr, bbox)
        cx, cy = transform_lonlat_to_projected(xr, yr, crs['src_crs'], crs['dst_crs'], crs.get('post_ops', {}))
        log(f'[01] 相机坐标为经纬度；坐标系 {crs["name"]}（{crs["dst_crs"]}）；相机到点云中心的水平距离中位数 {dmed:.1f} m')
    else:
        cx, cy, how, dmed = projected_positions(xr, yr, bbox)
        crs = {'name': f'projected_as_is ({how})', 'src_crs': None, 'dst_crs': None, 'post_ops': {}}
        log(f'[01] 相机坐标为投影坐标（{how}）；相机到点云中心的水平距离中位数 {dmed:.1f} m')
    if dmed > 2000:
        raise SystemExit('相机位置与点云相距过远（> 2 km），坐标系可能不对应。请确认观测表的坐标与点云属于同一地区，'
                         '必要时在配置中指定 crs.force_candidate_name。')
    zoff = float((cfg.get('crs', {}) or {}).get('manual_vertical_offset_m', 0.0) or 0.0)
    origin = np.array([0.5 * (bbox['xmin'] + bbox['xmax']), 0.5 * (bbox['ymin'] + bbox['ymax']), bbox['zmed']])
    P = np.column_stack([cx, cy, np.array([r['cam_alt'] for r in rows]) + zoff])

    # ---------- 初始光轴 ----------
    cam = dict(cfg.get('camera_model', {}) or {})
    az = np.array([r['table_azimuth_deg'] for r in rows])
    zen = np.array([r['table_zenith_deg'] for r in rows])
    D, vinfo = choose_view_directions(P, az, zen, bbox, cam)
    if vinfo['mode'] == 'table':
        log(f'[01] 初始光轴：采用观测表角度（{vinfo["convention"]}）；各景光轴汇聚残差中位 '
            f'{vinfo["median_residual_deg"]:.1f}°，P90 {vinfo["p90_residual_deg"]:.1f}°')
    else:
        log(f'[01] 初始光轴：{vinfo["reason"]}；改为指向{vinfo["target"]}')
    progress.tick()

    # ---------- 拍摄时间、太阳几何 ----------
    sol_cfg = cfg.get('solar_geometry', {}) or {}
    times, tinfo = resolve_scene_times(rows, sol_cfg) if is_lonlat else ({r['scene_id']: '' for r in rows}, {'source': 'none'})
    gamma = meridian_convergence_deg(float(np.nanmedian(xr)), float(np.nanmedian(yr)), crs) if is_lonlat else 0.0
    log(f'[01] 拍摄时间来源：{tinfo["source"]}' + (f'（钟差 {tinfo["clock_offset_s"]:.1f} s；'
        f'{tinfo["first_local"][:19]} → {tinfo["last_local"][:19]}）' if tinfo['source'] == 'hdr_camera_clock' else '')
        + f'；子午线收敛角 γ = {gamma:.3f}°（太阳方位角加 γ 换到格网坐标）')
    scenes, table = {}, []
    for i, r in enumerate(rows):
        if is_lonlat and times.get(r['scene_id']):
            sg = solar_geometry(times[r['scene_id']], r['cam_y_raw'], r['cam_x_raw'],
                                tz_name=str(sol_cfg.get('timezone', 'Asia/Shanghai')),
                                assume_naive_local=bool(sol_cfg.get('assume_naive_time_is_local', True)))
        else:
            sg = solar_geometry('', 0.0, 0.0)
        if sg['valid']:
            zr, ar = math.radians(sg['solar_zenith_deg']), math.radians(sg['solar_azimuth_deg'] + gamma)
            sg['solar_azimuth_grid_deg'] = float((sg['solar_azimuth_deg'] + gamma) % 360.0)
            sg['sun_dir_xyz'] = [math.sin(zr) * math.sin(ar), math.sin(zr) * math.cos(ar), math.cos(zr)]
        else:
            sg['solar_azimuth_grid_deg'] = float('nan')
        fwd = D[i]
        right, down, fwd = build_camera_frame(fwd, roll_deg=float(cam.get('roll_deg', 0.0)))
        R = build_world_to_camera_matrix(right, down, fwd)
        C = P[i]
        vz = float(np.degrees(np.arccos(np.clip(-fwd[2], -1.0, 1.0))))
        va = float(np.degrees(np.arctan2(fwd[0], fwd[1])) % 360.0)
        width = int(cam.get('image_width') or r['samples'])
        height = int(cam.get('image_height') or r['lines'])
        if (width, height) != (r['samples'], r['lines']):
            raise SystemExit(f'{r["scene_id"]}: 配置的影像尺寸 {width}x{height} 与数据 {r["samples"]}x{r["lines"]} 不一致')
        scenes[r['scene_id']] = {
            **{k: r[k] for k in ('hdr_path', 'data_path', 'samples', 'lines', 'bands', 'data_type', 'interleave',
                                 'byte_order', 'header_offset', 'reflectance_scale_factor', 'wavelengths')},
            'gps_time': r['gps_time'], 'camera_xyz_gnss': C.tolist(), 'world_to_camera_R_init': R.tolist(),
            'view_zenith_deg': vz, 'view_azimuth_deg': va,
            'solar_zenith_deg': sg['solar_zenith_deg'], 'solar_azimuth_deg': sg['solar_azimuth_deg'],
            'solar_azimuth_grid_deg': sg['solar_azimuth_grid_deg'],
            'sun_dir_xyz': sg['sun_dir_xyz'], 'datetime_local_iso': sg['datetime_local_iso'],
        }
        table.append({
            'scene_id': r['scene_id'], 'data_path': r['data_path'], 'obs_file': r['obs_file'], 'obs_row': r['obs_row'],
            'obs_label': r['obs_label'], 'samples': r['samples'], 'lines': r['lines'], 'bands': r['bands'],
            'reflectance_scale_factor': r['reflectance_scale_factor'], 'gps_time': r['gps_time'],
            'cam_x_raw': r['cam_x_raw'], 'cam_y_raw': r['cam_y_raw'], 'cam_alt': r['cam_alt'],
            'cam_x': C[0], 'cam_y': C[1], 'cam_z': C[2],
            'table_azimuth_deg': r['table_azimuth_deg'], 'table_zenith_deg': r['table_zenith_deg'],
            'view_zenith_deg': vz, 'view_azimuth_deg': va, 'forward_x': fwd[0], 'forward_y': fwd[1], 'forward_z': fwd[2],
            'datetime_local': sg['datetime_local_iso'],
            'solar_zenith_deg': sg['solar_zenith_deg'], 'solar_azimuth_deg': sg['solar_azimuth_deg'],
            'solar_azimuth_grid_deg': sg['solar_azimuth_grid_deg'], 'solar_valid': sg['valid'],
        })
    camera_model = {
        'image_width': int(cam.get('image_width') or rows[0]['samples']),
        'image_height': int(cam.get('image_height') or rows[0]['lines']),
        'fov_h_deg': float(cam.get('fov_h_deg', 35.0)), 'fov_v_deg': float(cam.get('fov_v_deg', 35.0)),
        'flip_u': bool(cam.get('flip_u', False)), 'flip_v': bool(cam.get('flip_v', False)),
    }
    write_csv(pd.DataFrame(table), out_dir / 'scene_table.csv')
    save_json({'origin_xyz': origin.tolist(), 'crs': crs, 'vertical_offset_m': zoff,
               'registration_pointcloud': str(reg_cloud), 'registration_pointcloud_bbox': bbox,
               'initial_view_directions': vinfo, 'camera_model': camera_model,
               'acquisition_time': tinfo, 'meridian_convergence_deg': gamma, 'scenes': scenes},
              out_dir / 'scenes.json')
    progress.tick()
    log(f'[01] 完成：{len(scenes)} 景 → {out_dir}（{time.time() - t0:.0f}s）')


if __name__ == '__main__':
    main()
