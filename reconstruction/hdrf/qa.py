"""Screen scene radiometry and reuse recorded exclusions during fusion and validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import model as M
from .history import model_specs as HISTORY


def load_frozen_scene_qa(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run scene_qa.py with --prepare-if-missing after building observations.')
    result = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(result.get('scenes'), list):
        raise ValueError(f'Invalid scene screening record in {path}')
    return result


def scene_radiometric_qa(data, spec_name: str = 'GL', min_train: int = 3, z_max: float = 6.0,
                         s_min: float = 0.10, log=None) -> dict:
    spec = HISTORY.get_spec(spec_name)
    r = M.lovo_predict(data, spec, min_train=min_train)
    P = r['pred']
    Y = data['y'].astype(np.float64)
    ok = (r['n_train'] >= min_train) & np.all(np.isfinite(P), 1)
    kk = data['k'].astype(np.int64)
    K = len(data.scenes)
    B = Y.shape[1]
    L = np.full((K, B), np.nan)
    n = np.zeros(K, np.int64)
    eps = 1e-4
    for k in range(K):
        m = ok & (kk == k)
        n[k] = int(m.sum())
        if n[k] < 1000:
            continue
        L[k] = np.median(np.log(np.maximum(Y[m], eps) / np.maximum(P[m], eps)), axis=0)
    good = np.isfinite(L).any(axis=1)
    s = np.full(K, np.nan)
    if good.any():
        s[good] = np.nanmedian(np.abs(L[good]), axis=1)
    med = float(np.median(s[good])) if good.any() else float('nan')
    mad = float(1.4826 * np.median(np.abs(s[good] - med))) if good.any() else float('nan')
    z = (s - med) / max(mad, 1e-6)
    flag = good & (z > z_max) & (s > s_min)
    rows = []
    for k in range(K):
        row = {'scene_id': data.scenes[k], 'n_obs': int(n[k]), 'score': float(s[k]) if good[k] else None,
               'robust_z': float(z[k]) if good[k] else None, 'excluded': bool(flag[k])}
        for b in range(B):
            row[f'median_log_ratio_{data.band_names[b]}'] = float(L[k, b]) if np.isfinite(L[k, b]) else None
        rows.append(row)
    excluded = [data.scenes[k] for k in np.flatnonzero(flag)]
    if log is not None:
        top = np.argsort(-np.nan_to_num(s, nan=-1))[:5]
        log('逐景辐射一致性：分数中位数 %.3f，MAD %.3f；最大 5 景 %s' % (
            med, mad, ', '.join(f'{data.scenes[k][-3:]} s={s[k]:.3f} z={z[k]:.1f}' for k in top)))
        log(f'剔除 {excluded if excluded else "无"}（z > {z_max:g} 且 s > {s_min:g}）')
    return {'model': spec_name, 'z_max': z_max, 's_min': s_min, 'score_median': med, 'score_mad': mad,
            'excluded': excluded, 'scenes': rows}
