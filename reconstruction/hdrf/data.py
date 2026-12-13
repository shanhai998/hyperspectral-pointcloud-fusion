# -*- coding: utf-8 -*-
"""
hdrf.data —— 读取融合第 3 步的支撑单元观测表（fusion\\<点云>\\03_observations\\s<尺度>）
=========================================================================

ObsData 字段（每行 = 一个支撑单元在一景中的一次观测）
  k        场景序号（0..K−1，与 meta['scenes'] 对应）
  unit     支撑单元号（与 units.npz 对应）
  y        (N, B) 足迹平均表观 HDRF（白板反射率因子）
  w        观测权重（配准精度 × 足迹纯度）
  f_sun / f_sun_small / f_sun_mid / f_sun_ctx / svf_fp / p_back / p_fore / p_self / f_valid   LiDAR 渲染的足迹组成
  mu_v、cos_phase、vza、raa、range_m、off_axis_deg、dz_sensor、cos_vn、cos_v_top、cos_v_gnd   观测几何
默认只保留“清晰观测”：p_self ≥ clear_min_p_self 且 f_valid ≥ clear_min_f_valid（配置 fusion 段）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ObsData:
    def __init__(self):
        self.cols: dict[str, np.ndarray] = {}
        self.units: dict[str, np.ndarray] = {}
        self.meta: dict = {}
        self.band_names: list[str] = []
        self.wavelengths: list[float] = []
        self.scenes: list[str] = []

    def __getitem__(self, k):
        return self.cols[k]

    def __contains__(self, k):
        return k in self.cols

    @property
    def n(self) -> int:
        return int(self.cols['k'].size)

    def subset(self, mask: np.ndarray) -> 'ObsData':
        out = ObsData()
        out.cols = {k: v[mask] for k, v in self.cols.items()}
        out.units, out.meta, out.band_names, out.wavelengths, out.scenes = (self.units, self.meta, self.band_names,
                                                                            self.wavelengths, self.scenes)
        return out


def qa_excluded_scenes(obs_dir: str | Path) -> list[str]:
    """逐景辐射一致性检查（reconstruction/scene_qa.py）剔除的场景：<03_observations>\\scene_qa.json。"""
    p = Path(obs_dir).parent / 'scene_qa.json'
    if not p.exists():
        return []
    try:
        return [str(s_) for s_ in (json.loads(p.read_text(encoding='utf-8')).get('excluded') or [])]
    except (OSError, ValueError):
        return []


def load_observations(obs_dir: str | Path, clear_only: bool = True, min_p_self: float = 0.5, min_f_valid: float = 0.9,
                      unit_stride: int = 1, bands: list[str] | None = None, log=print,
                      compact_units: bool | None = None, apply_qa: bool = True) -> ObsData:
    """
    读取一个尺度的观测表目录（<fusion>\\03_observations\\s<尺度>）。
    unit_stride>1 时按单元号抽稀（unit % stride == 0），用于快速试验或控制内存（评价的是全部观测的一个单元子集）。
    compact_units（默认在抽稀时开启）：只保留有观测的单元并重新编号（单元表与 unit 列一致地子集化），
    使逐单元数组的大小只取决于参与评价的单元数。原单元号保存在 meta['_unit_ids']。
    apply_qa：剔除逐景辐射一致性检查标为异常的场景（scene_qa.json；剔除后场景序号 k 重新连续编号）。
    """
    obs_dir = Path(obs_dir)
    meta = json.loads((obs_dir / 'observations_meta.json').read_text(encoding='utf-8'))
    with np.load(obs_dir / 'units.npz') as z:
        units = {k: z[k] for k in z.files}
    names = list(meta['band_names'])
    wls = list(meta['wavelengths_nm'])
    # BRF 拟合、光谱权重和大气项只使用物理反射率波段。指数保存在原始观测表及融合点云中。
    sel = [j for j, wl in enumerate(wls) if wl > 0] if bands is None else [names.index(b) for b in bands]
    if not sel or any(wls[j] <= 0 for j in sel):
        raise ValueError('BRF 重建需要物理反射率波段，请在 subset_indices 中选入反射率波段')
    names = [names[j] for j in sel]
    wls = [wls[j] for j in sel]
    scenes = list(meta['scenes'])
    qa_ex = qa_excluded_scenes(obs_dir) if apply_qa else []
    if qa_ex:
        scenes = [s_ for s_ in scenes if s_ not in set(qa_ex)]
        log(f'[data] 逐景辐射一致性检查剔除 {qa_ex}（scene_qa.json）')
    parts: dict[str, list] = {}
    f32 = ('w', 'f_sun', 'svf_fp', 'p_back', 'p_fore', 'p_self', 'f_valid', 'vx', 'vy', 'vz', 'cos_phase', 'range_m',
           'off_axis_deg', 'f_sun_small', 'f_sun_mid', 'f_sun_ctx')
    for k, sid in enumerate(scenes):
        p = obs_dir / f'scene_{sid}.npz'
        if not p.exists():
            log(f'[data] 缺少 {p.name}，跳过')
            continue
        with np.load(p) as z:
            unit = z['unit']
            if unit.size == 0 or 'p_self' not in z.files:      # 该景没有本尺度的观测（如点级只含部分分块）
                continue
            m = np.ones(unit.size, bool)
            if clear_only:
                m &= (z['p_self'] >= min_p_self) & (z['f_valid'] >= min_f_valid)
            if unit_stride > 1:
                m &= (unit % unit_stride) == 0
            y = z['vals'][m][:, sel].astype(np.float32)
            m2 = np.all(np.isfinite(y), axis=1)
            cam_z = float(meta['solar'][sid]['camera_xyz'][2]) - float(meta['origin_xyz'][2])
            take = {'k': np.full(int(m2.sum()), k, np.int16), 'unit': unit[m][m2].astype(np.int32), 'y': y[m2]}
            for c in f32:
                if c in z.files:
                    take[c] = z[c][m][m2].astype(np.float32)
            # 旧版目录结构（0.25 m 足迹 + f_sun_s1.00 等）兼容
            if 'f_sun_ctx' not in take and 'f_sun_s1.00' in z.files:
                take['f_sun_ctx'] = z['f_sun_s1.00'][m][m2].astype(np.float32)
            if 'f_sun_small' not in take and 'f_sun_s0.10' in z.files:
                take['f_sun_small'] = z['f_sun_s0.10'][m][m2].astype(np.float32)
            if 'f_sun_mid' not in take and 'f_sun_s0.50' in z.files:
                take['f_sun_mid'] = z['f_sun_s0.50'][m][m2].astype(np.float32)
            # 传感器与单元的高差（气层厚度）
            take['dz_sensor'] = (cam_z - units['z'][take['unit']]).astype(np.float32)
        for key, arr in take.items():
            parts.setdefault(key, []).append(arr)
    d = ObsData()
    d.cols = {k: np.concatenate(v) for k, v in parts.items()}
    if compact_units is None:
        compact_units = unit_stride > 1
    if compact_units:
        uid = np.unique(d.cols['unit'])
        d.cols['unit'] = np.searchsorted(uid, d.cols['unit']).astype(np.int32)
        units = {k: (v[uid] if np.ndim(v) and len(v) == len(units['n_points']) else v) for k, v in units.items()}
        meta['_unit_ids'] = uid
    d.units = units
    d.meta = meta
    d.band_names = names
    d.wavelengths = [float(w) for w in wls]
    d.scenes = scenes
    d.meta.setdefault('support_m', 0.25)
    d.meta['_qa_excluded'] = qa_ex
    # 太阳几何（逐景）
    sza = np.array([float(meta['solar'][s]['solar_zenith_deg']) for s in scenes])
    saa = np.array([float(meta['solar'][s]['solar_azimuth_grid_deg']) for s in scenes])
    d.meta['_sza'] = sza
    d.meta['_saa'] = saa
    vz = np.clip(d.cols['vz'].astype(np.float64), -1, 1)
    d.cols['mu_v'] = vz.astype(np.float32)
    d.cols['vza'] = np.degrees(np.arccos(vz)).astype(np.float32)
    add_view_terms(d.cols, units, d.cols['unit'])
    vaa = np.degrees(np.arctan2(d.cols['vx'], d.cols['vy']))
    d.cols['raa'] = ((vaa - saa[d.cols['k']] + 180.0) % 360.0 - 180.0).astype(np.float32)
    return d


def add_view_terms(cols: dict, units: dict, unit: np.ndarray) -> None:
    """由单元法向与视线方向计算 cos_vn（单元表面，按平面度加权）、cos_v_top（冠层顶面）、cos_v_gnd（地面）。"""
    V = np.column_stack([cols['vx'], cols['vy'], cols['vz']]).astype(np.float64)
    if 'nx' in units:
        # 单元表面法向与视线夹角的余弦（投影缩短效应）；法向置信度（平面度）低时趋于 0.5（随机朝向的期望值）
        n_ = np.column_stack([units['nx'], units['ny'], units['nz']])[unit].astype(np.float64)
        c_ = units['normal_conf'][unit].astype(np.float64)
        cvn = np.abs(np.einsum('ij,ij->i', n_, V))
        cols['cos_vn'] = (c_ * cvn + (1 - c_) * 0.5).astype(np.float32)
    if 'top_nx' in units:
        n_ = np.column_stack([units['top_nx'], units['top_ny'], units['top_nz']])[unit].astype(np.float64)
        cols['cos_v_top'] = np.einsum('ij,ij->i', n_, V).astype(np.float32)
    if 'gnd_nx' in units:
        n_ = np.column_stack([units['gnd_nx'], units['gnd_ny'], units['gnd_nz']])[unit].astype(np.float64)
        cols['cos_v_gnd'] = np.einsum('ij,ij->i', n_, V).astype(np.float32)


def ndvi_index(names: list[str], wls: list[float], red_nm: float = 670.0, nir_nm: float = 850.0) -> tuple[int, int] | None:
    if not wls:
        return None
    jr = int(np.argmin(np.abs(np.asarray(wls) - red_nm)))
    jn = int(np.argmin(np.abs(np.asarray(wls) - nir_nm)))
    if abs(wls[jr] - red_nm) > 10 or abs(wls[jn] - nir_nm) > 10:
        return None
    return jr, jn
