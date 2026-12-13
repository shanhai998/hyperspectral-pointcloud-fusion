# -*- coding: utf-8 -*-
"""
opf_hsi.common — 配置读取、输出目录约定与通用 I/O（hpf_v1，基于 hpf_v4）。

输出目录约定（hpf_v1）：
    <project.output_parent>\\<工程文件夹名>\\{fusion|reconstruction|lovo}\\<点云名>[_allbands]\\
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import yaml


# =============================================================================
# 配置
# =============================================================================
def _safe_name(value: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '_', str(value)).strip(' .')
    if not name:
        raise ValueError(f'无法由 {value!r} 生成目录名')
    return name


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """
    读取 hpf_v1 配置并生成输出目录：

        <output_parent>\\<工程名>\\fusion\\<点云名>\\           融合（01–04 步）
        <output_parent>\\<工程名>\\reconstruction\\<点云名>\\   重建
        <output_parent>\\<工程名>\\lovo\\<点云名>\\             留一视角验证

    工程名默认为工程文件夹名（hpf_v1），点云名为 paths.pointcloud 的文件名（如 1ha_s）。
    兼容 v4 键名：paths.pointcloud_ply / registration_pointcloud_ply。
    """
    config_file = Path(config_path).resolve()
    with open(config_file, 'r', encoding='utf-8-sig') as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f'配置文件必须是 YAML 映射: {config_file}')
    project_dir = (config_file.parent.parent / str((cfg.get('project') or {}).get('project_dir') or '.')).resolve()
    project = cfg.setdefault('project', {})
    project_name = _safe_name(project.get('name') or project_dir.name)
    paths = cfg.setdefault('paths', {})
    for key in ('ref_root', 'observation_source', 'bref_excel', 'pointcloud', 'pointcloud_ply',
                'registration_pointcloud', 'registration_pointcloud_ply'):
        if paths.get(key):
            paths[key] = str((project_dir / paths[key]).resolve())
    registration = cfg.get('registration') or {}
    if registration.get('import_from'):
        registration['import_from'] = str((project_dir / registration['import_from']).resolve())
    if paths.get('pointcloud') and not paths.get('pointcloud_ply'):
        paths['pointcloud_ply'] = paths['pointcloud']
    if paths.get('pointcloud_ply') and not paths.get('pointcloud'):
        paths['pointcloud'] = paths['pointcloud_ply']
    if not paths.get('registration_pointcloud_ply'):
        paths['registration_pointcloud_ply'] = paths.get('registration_pointcloud') or paths.get('pointcloud_ply')
    # PureWindowsPath 同时识别 \\ 与 /，保证 Windows 路径在任何系统上都取到正确的文件名
    cloud_stem = _safe_name(project.get('run_name') or PureWindowsPath(str(paths.get('pointcloud_ply', 'pointcloud'))).stem)
    band_mode = str((cfg.get('bands', {}) or {}).get('mode', 'subset')).strip().lower()
    if band_mode not in {'subset', 'all'}:
        raise ValueError(f"bands.mode 只能是 subset 或 all，当前为 {band_mode}")
    output_parent = project.get('output_parent')
    if not output_parent:
        raise ValueError('请在配置中设置 project.output_parent')
    configured_root = project_dir / str(output_parent) / project_name
    output_base = (project_dir / os.environ.get('HPF_RESULTS_ROOT', str(configured_root))).resolve()
    tag = f'{cloud_stem}_allbands' if band_mode == 'all' else cloud_stem
    fusion_root = output_base / 'fusion' / tag
    base_scale = float((cfg.get('fusion', {}) or {}).get('support_m', 0.25))
    project.update({
        'name': project_name,
        'project_dir': str(project_dir),
        'output_base': str(output_base),
        'output_root': str(fusion_root),
        'pointcloud_stem': cloud_stem,
        'run_tag': tag,
        'band_mode': band_mode,
        'all_bands': band_mode == 'all',
    })
    cfg['dirs'] = {
        'base': str(output_base),
        'root': str(fusion_root),
        'scenes': str(fusion_root / '01_scenes'),
        'registration': str(fusion_root / '02_registration'),
        'observations_root': str(fusion_root / '03_observations'),
        'observations': str(fusion_root / '03_observations' / f's{base_scale:.2f}'),   # 基础尺度（产品）
        'fusion': str(fusion_root / '04_fusion'),
        'cache': str(fusion_root / '_cache'),
        'logs': str(fusion_root / 'logs'),
        'reconstruction': str(output_base / 'reconstruction' / tag),
        'lovo': str(output_base / 'lovo' / tag),
    }
    cfg['_config_path'] = str(config_file)
    cfg['_project_dir'] = str(project_dir)
    return cfg


def support_scales(cfg: Dict[str, Any]) -> list:
    """多尺度支撑单元的边长列表（m，升序，含基础尺度 fusion.support_m）。"""
    fc = cfg.get('fusion', {}) or {}
    base = float(fc.get('support_m', 0.25))
    sc = [float(x) for x in (fc.get('scales_m') or [base])]
    if all(abs(x - base) > 1e-9 for x in sc):
        sc.append(base)
    return sorted(set(round(x, 4) for x in sc))


def observation_dir(cfg: Dict[str, Any], scale: float | None = None) -> Path:
    """尺度 scale（默认基础尺度）的观测表目录：<fusion>\\03_observations\\s0.25 等。"""
    if scale is None:
        return Path(cfg['dirs']['observations'])
    return Path(cfg['dirs']['observations_root']) / f's{float(scale):.2f}'


def resolve_project_path(cfg: Dict[str, Any], value: str | Path) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else Path(cfg['_project_dir']) / p


# =============================================================================
# 通用 I/O
# =============================================================================
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f'无法序列化 {type(o)}')


def _json_clean(o):
    """NaN/Inf → null（标准 JSON 不允许 NaN），并把 numpy 类型转成 Python 类型。"""
    if isinstance(o, dict):
        return {str(k): _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(_json_clean(data), f, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False)
    os.replace(tmp, p)


def load_json(path: str | Path) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'表格不存在: {p}')
    ext = p.suffix.lower()
    if ext in ['.csv', '.txt', '.tsv']:
        for enc in ('utf-8-sig', 'gb18030'):
            try:
                return pd.read_csv(p, encoding=enc, sep=None, engine='python')
            except UnicodeDecodeError:
                continue
        raise ValueError(f'无法识别表格编码: {p}')
    if ext in ['.xlsx', '.xlsm']:
        return pd.read_excel(p, engine='openpyxl')
    if ext == '.xls':
        return pd.read_excel(p, engine='xlrd')
    raise ValueError(f'不支持的表格格式: {p}')


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding='utf-8-sig')


class Tee:
    """同时写控制台与日志文件。"""

    def __init__(self, log_path: str | Path):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(log_path, 'a', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        if self.stdout is not None:
            try:
                self.stdout.write(s)
            except (OSError, ValueError, UnicodeEncodeError):
                pass
        self.f.write(s)
        if '\n' in s:
            self.f.flush()

    def flush(self):
        if self.stdout is not None:
            try:
                self.stdout.flush()
            except (OSError, ValueError):
                pass
        self.f.flush()


def start_log(cfg: Dict[str, Any], step: str, log_dir: str | Path | None = None) -> None:
    """控制台输出同时写入 <log_dir>/<step>.log（默认 fusion 的 logs 目录）。"""
    import time
    log_path = Path(str(log_dir or cfg['dirs']['logs'])) / f'{step}.log'
    tee = Tee(log_path)
    tee.f.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {step} =====\n')
    sys.stdout = tee


# =============================================================================
# 场景文件、波段
# =============================================================================
def normalize_text(s: object) -> str:
    if s is None:
        return ''
    return str(s).strip().lower().replace(' ', '').replace('(', '').replace(')', '')


def extract_scene_key_from_ref_name(name: str) -> str:
    base = Path(name).stem
    m = re.match(r'^(.*?)(_ref)$', base, flags=re.IGNORECASE)
    return m.group(1) if m else base


def extract_scene_key_from_excel_label(label: object) -> str:
    s = os.path.basename(str(label).strip())
    s = re.sub(r'\.tif{1,2}$', '', s, flags=re.IGNORECASE)
    s = re.sub(r'_pan$', '', s, flags=re.IGNORECASE)
    return s


def list_hdr_files(ref_root: str | Path) -> List[Path]:
    ref_root = Path(ref_root)
    files = list(ref_root.glob('*_REF.hdr')) + list(ref_root.glob('*_ref.hdr'))
    if not files:
        files = list(ref_root.glob('*.hdr')) + list(ref_root.glob('*.HDR'))
    unique: dict[str, Path] = {}
    for fp in files:
        unique.setdefault(str(fp.resolve()).lower(), fp.resolve())
    return sorted(unique.values(), key=lambda x: x.name.lower())


def derive_data_path_from_hdr(hdr_path: str | Path) -> Path:
    hdr_path = Path(hdr_path)
    stem = hdr_path.with_suffix('')
    for suffix in ['.cue', '.CUE', '.bin', '.BIN', '.dat', '.DAT', '.img', '.IMG', '.raw', '.RAW']:
        p = Path(str(stem) + suffix)
        if p.exists():
            return p
    if stem.exists():
        return stem
    raise FileNotFoundError(f'未找到与 hdr 配套的数据文件: {hdr_path}')


def get_band_selection(cfg: Dict[str, Any], total_bands: int, wavelengths: Sequence[float] | None) -> list[int]:
    """返回 0-based 波段索引（bands.mode=all 时为全部波段）。"""
    bands_cfg = cfg.get('bands', {}) or {}
    mode = str(bands_cfg.get('mode', 'subset')).lower().strip()
    if mode == 'all':
        return list(range(int(total_bands)))
    indices: List[int] = []
    subset_indices = bands_cfg.get('subset_indices', []) or []
    subset_wavelengths = bands_cfg.get('subset_wavelengths_nm', []) or []
    if subset_indices:
        for band_no in subset_indices:
            idx = int(band_no) - 1
            if idx < 0 or idx >= total_bands:
                raise ValueError(f'波段号越界: {band_no}（有效范围 1..{total_bands}）')
            indices.append(idx)
    elif subset_wavelengths:
        if wavelengths is None or len(wavelengths) != total_bands:
            raise ValueError('配置了 subset_wavelengths_nm，但 hdr 波长信息不完整')
        wav = np.asarray(wavelengths, dtype=np.float64)
        for target in subset_wavelengths:
            indices.append(int(np.argmin(np.abs(wav - float(target)))))
    else:
        raise ValueError('bands.mode=subset 时需配置 subset_indices 或 subset_wavelengths_nm')
    return sorted(dict.fromkeys(indices))
