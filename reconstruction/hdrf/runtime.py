# -*- coding: utf-8 -*-
"""hdrf.runtime —— 重建与留一视角验证脚本共用的配置、日志与输出工具。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HPF_ROOT = Path(__file__).resolve().parents[2]           # hpf_v1 工程根目录
for sub in ('fusion', 'reconstruction'):
    p = str(HPF_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from opf_hsi.common import ensure_dir, load_config, save_json, start_log, write_csv   # noqa: E402


def setup(config_path: str, stage: str, step: str, models: list[str | None] | None = None):
    """读取配置、建立输出目录（dirs[stage]）、把控制台输出同时写入 <输出目录>/logs/<step>.log。"""
    cfg = load_config(config_path)
    if models is not None:
        from . import model as M
        default = (cfg.get('reconstruction', {}) or {}).get('model', 'final')
        selected = [M.get_spec(name or default)['name'] for name in models]
        if selected:
            # Public configurations always have separate current output paths.
            suffix = 'PDR' if 'PDR' in selected else (selected[0] if len(selected)==1 else 'model_comparison')
            cfg['dirs'][stage] = str(Path(cfg['dirs'][stage]) / suffix)
    out_dir = ensure_dir(cfg['dirs'][stage])
    start_log(cfg, step, log_dir=out_dir / 'logs')
    t0 = time.time()

    def log(msg: str) -> None:
        print(f'[{step} {time.strftime("%H:%M:%S")}] {msg}', flush=True)
    return cfg, out_dir, log, t0


def report_bands(data, cfg) -> tuple[list[int], dict[str, tuple[int, int]]]:
    """选取报告用物理波段，并将要从重建反射率计算的指数对应到光谱列。"""
    import numpy as np
    from .data import ndvi_index
    bc = cfg.get('bands', {}) or {}
    if 'report_indices' in bc:
        # 元数据包含源文件列号；data 可能仅加载了其中一部分反射率列。
        by_name = {name: i + 1 for name, i in zip(data.meta['band_names'], data.meta['bands_0based'])}
        columns = {by_name[name]: j for j, name in enumerate(data.band_names)}
        requested = list(dict.fromkeys(bc['report_indices']))
        selected = [columns[b] for b in requested if b in columns]
        pairs = {}
        for b, name, low, high in ((165, 'NDVI', 81, 126), (168, 'NDWI', 126, 51)):
            if b in requested and b not in columns and low in columns and high in columns:
                pairs[name] = (columns[low], columns[high])
        return selected, pairs

    rep = bc.get('report_nm') or data.wavelengths
    idx = []
    for w in rep:
        j = int(np.argmin(np.abs(np.asarray(data.wavelengths) - float(w))))
        if abs(data.wavelengths[j] - float(w)) <= 10 and j not in idx:
            idx.append(j)
    nd = bc.get('ndvi') or {'red_nm': 670, 'nir_nm': 850}
    pair = ndvi_index(data.band_names, data.wavelengths, float(nd['red_nm']), float(nd['nir_nm']))
    return idx, {'NDVI': pair} if pair is not None else {}


def band_report_indices(data, cfg) -> tuple[list[int], tuple[int, int] | None]:
    """保留旧脚本使用的返回值（物理波段、NDVI 波段对）。"""
    bands, pairs = report_bands(data, cfg)
    return bands, pairs.get('NDVI')


def clear_thresholds(cfg) -> tuple[float, float]:
    fc = cfg.get('fusion', {}) or {}
    return float(fc.get('clear_min_p_self', 0.5)), float(fc.get('clear_min_f_valid', 0.9))


def tile_folds(units: dict, n_folds: int, seed: int):
    """把 10 m 分块随机分到 n_folds 折，返回每个单元的折号。"""
    import numpy as np
    tiles = np.unique(units['tile_id'])
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(tiles.size)
    fold_of_tile = np.empty(tiles.size, np.int64)
    fold_of_tile[perm] = np.arange(tiles.size) % int(n_folds)
    return fold_of_tile[np.searchsorted(tiles, units['tile_id'])]


__all__ = ['setup', 'report_bands', 'band_report_indices', 'clear_thresholds', 'tile_folds', 'save_json', 'write_csv', 'ensure_dir']
