# -*- coding: utf-8 -*-
"""
hdrf.metrics —— 精度指标
=======================

对每个响应（反射率波段、NDVI 或 NDWI）：
  R2      = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²（ȳ 为全部评价观测的均值）
  RMSE、MAE、bias（ŷ − y 的均值）、nRMSE = RMSE / 均值
  R2_dir  = 1 − Σ(y − ŷ)² / Σ(y − μ)²，μ 为同一折中该单元训练视角观测的加权均值（各向同性基线）。
            R2_dir 只评价“视角间的方向变化”是否被预测出来：去掉了单元之间的差异（审稿人 1 的建议），
            各向同性基线的 R2_dir = 0，越大说明方向重建越好；负值表示比各向同性基线还差。
  corr_dir = corr(y − μ, ŷ − μ)
另给出逐景（每景一个 R2/RMSE）与逐空间分块（10 m × 10 m）指标的中位数和四分位距，
以及按训练视角数、单元光照类别分组的 R2，避免数千万条高度相关的观测混在一起评价。
"""
from __future__ import annotations

import numpy as np


def _r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 3:
        return np.nan
    y, p = y[m], p[m]
    sst = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / sst) if sst > 0 else np.nan


def basic(y, p, mu=None) -> dict:
    m = np.isfinite(y) & np.isfinite(p)
    if mu is not None:
        m &= np.isfinite(mu)
    y, p = y[m], p[m]
    if y.size < 3:
        return {'n': int(y.size)}
    e = p - y
    out = {'n': int(y.size), 'R2': _r2(y, p), 'RMSE': float(np.sqrt(np.mean(e ** 2))), 'MAE': float(np.mean(np.abs(e))),
           'bias': float(np.mean(e)), 'mean_obs': float(np.mean(y))}
    out['nRMSE'] = out['RMSE'] / out['mean_obs'] if out['mean_obs'] != 0 else np.nan
    if mu is not None:
        mu = mu[m]
        d = y - mu
        sdd = np.sum(d ** 2)
        out['R2_dir'] = float(1 - np.sum((y - p) ** 2) / sdd) if sdd > 0 else np.nan
        dp = p - mu
        out['corr_dir'] = float(np.corrcoef(d, dp)[0, 1]) if np.std(dp) > 0 else np.nan
        out['RMSE_iso'] = float(np.sqrt(np.mean(d ** 2)))
    return out


def grouped(y, p, groups, min_n: int = 200) -> dict:
    """逐组 R2 与 RMSE 的分布（中位数、四分位、最小值），组 = 场景或空间分块。"""
    m = np.isfinite(y) & np.isfinite(p)
    y, p, g = y[m], p[m], groups[m]
    r2s, rmses = [], []
    for gv in np.unique(g):
        s = g == gv
        if s.sum() < min_n:
            continue
        r2s.append(_r2(y[s], p[s]))
        rmses.append(float(np.sqrt(np.mean((y[s] - p[s]) ** 2))))
    r2s = np.asarray(r2s, dtype=np.float64)
    rmses = np.asarray(rmses, dtype=np.float64)
    if r2s.size == 0:
        return {'groups': 0}
    q = lambda a, x: float(np.nanpercentile(a, x))
    return {'groups': int(r2s.size), 'R2_median': q(r2s, 50), 'R2_q25': q(r2s, 25), 'R2_q75': q(r2s, 75),
            'R2_min': float(np.nanmin(r2s)), 'RMSE_median': q(rmses, 50), 'RMSE_q25': q(rmses, 25), 'RMSE_q75': q(rmses, 75)}


def per_group_table(y, p, groups, min_n: int = 50) -> list[dict]:
    m = np.isfinite(y) & np.isfinite(p)
    y, p, g = y[m], p[m], groups[m]
    rows = []
    for gv in np.unique(g):
        s = g == gv
        if s.sum() < min_n:
            continue
        rows.append({'group': int(gv), 'n': int(s.sum()), 'R2': _r2(y[s], p[s]),
                     'RMSE': float(np.sqrt(np.mean((y[s] - p[s]) ** 2))), 'bias': float(np.mean(p[s] - y[s]))})
    return rows


def normalized_difference(Y, minus_col, plus_col):
    """将负反射率截为 0，再由分子中带负号和正号的两列计算归一化差值。"""
    minus = np.maximum(Y[:, minus_col], 0.0)
    plus = np.maximum(Y[:, plus_col], 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = (plus - minus) / (plus + minus)
    v[~np.isfinite(v)] = np.nan
    return v


def ndvi(Y, jr, jn):
    return normalized_difference(Y, jr, jn)


def evaluate(data, res: dict, report_idx: list[int], ndvi_idx, extra_groups: dict | None = None,
             mask: np.ndarray | None = None) -> dict:
    """res：lovo_predict 的结果。report_idx：要报告的波段序号。返回 {响应名: 指标}。"""
    Y = data['y'].astype(np.float64)
    P = res['pred']
    MU = res['iso']
    m = np.all(np.isfinite(P), axis=1) & np.all(np.isfinite(MU), axis=1)
    if mask is not None:
        m &= mask
    out = {}
    resp = [(data.band_names[j], Y[:, j], P[:, j], MU[:, j]) for j in report_idx]
    pairs = ndvi_idx if isinstance(ndvi_idx, dict) else ({'NDVI': ndvi_idx} if ndvi_idx is not None else {})
    for name, pair in pairs.items():
        resp.append((name, normalized_difference(Y, *pair), normalized_difference(P, *pair),
                     normalized_difference(MU, *pair)))
    k = data['k'].astype(np.int64)
    tile = data.units['tile_id'][data['unit']]
    for name, y, p, mu in resp:
        d = basic(y[m], p[m], mu[m])
        d['per_scene'] = grouped(y[m], p[m], k[m])
        d['per_tile'] = grouped(y[m], p[m], tile[m])
        if extra_groups:
            for gname, (gv, labels) in extra_groups.items():
                sub = {}
                for code, lab in labels.items():
                    s = m & (gv == code)
                    if s.sum() >= 100:
                        sub[lab] = {kk: v for kk, v in basic(y[s], p[s], mu[s]).items() if kk in ('n', 'R2', 'R2_dir', 'RMSE')}
                d[gname] = sub
        out[name] = d
    return out
