# -*- coding: utf-8 -*-
"""
point_level.py —— 点级LOVO与同点预测的水平聚合评价（hpf_v1）

本通用入口在逐点观测表上拟合所选模型；final当前为PDR，包含14项几何
响应与同点稳健方向残差。点级支撑标记不表示0.01 m独立光谱分辨率。是否保留
全部点、抽样比例及波段范围由观测导出元数据决定，不能一概视为25%点子集。

每个场景分别将同一批有效点的实测、预测和训练均值基线聚合到水平格网；NDVI 和 NDWI
由相应波段的格网平均反射率计算。各尺度不重新拟合，不是原生0.25 m体元精度。模型间
比较与有效性筛选使用本脚本原有协议。论文完整164波段主验证与多尺度聚合分别
使用run/pdr/01_run_pdr_full_spectrum.py和03_aggregate_pdr_predictions.py。

用法：python point_level.py --config <点级配置> [--models PDR,geometry_response]
      [--cells 0.25,0.5,1,2,5]
当模型列表包含PDR/final时，point_level_table.csv、point_level_summary.json
及日志写入配置lovo目录下的PDR子目录，保护历史结果；显式旧模型沿用原路径。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'reconstruction'))

import numpy as np
import pandas as pd

from hdrf import metrics as MET
from hdrf import model as M
from hdrf.data import load_observations
from hdrf.runtime import report_bands, clear_thresholds, save_json, setup, write_csv


def raster_eval(data, preds: dict, iso: np.ndarray, mask: np.ndarray, rep: list, index_pairs, cell: float, x0: float, y0: float,
                min_points: int = 1) -> dict:
    """把每一景的评价观测（点）按边长 cell 的平面格网聚合后评价。preds：{模型: (N,B) 预测}。"""
    o = np.flatnonzero(mask)
    u = data['unit'][o].astype(np.int64)
    k = data['k'][o].astype(np.int64)
    ix = np.floor((np.asarray(data.units['x'], np.float64)[u] - x0) / cell).astype(np.int64)
    iy = np.floor((np.asarray(data.units['y'], np.float64)[u] - y0) / cell).astype(np.int64)
    ix -= ix.min()
    iy -= iy.min()
    key = (k * (int(ix.max()) + 1) + ix) * (int(iy.max()) + 1) + iy
    gk, g = np.unique(key, return_inverse=True)
    n = np.bincount(g)
    ok = n >= min_points
    scene_g = np.zeros(gk.size, np.int64)
    scene_g[g] = k
    B = data['y'].shape[1]

    def agg(A):
        A = np.asarray(A[o], dtype=np.float64)
        out = np.stack([np.bincount(g, A[:, j], gk.size) for j in range(B)], 1) / n[:, None]
        return out[ok]

    Yc = agg(data['y'])
    Ic = agg(iso)
    sc = scene_g[ok]
    out = {'_cells': int(ok.sum()), '_mean_points_per_cell': float(n[ok].mean()) if ok.any() else 0.0}
    for mname, P in preds.items():
        Pc = agg(P)
        res = {}
        for j in rep:
            b_ = MET.basic(Yc[:, j], Pc[:, j], Ic[:, j])
            b_['per_scene'] = MET.grouped(Yc[:, j], Pc[:, j], sc, min_n=30)
            res[data.band_names[j]] = b_
        for name, pair in index_pairs.items():
            yv, pv, iv = (MET.normalized_difference(a, *pair) for a in (Yc, Pc, Ic))
            b_ = MET.basic(yv, pv, iv)
            b_['per_scene'] = MET.grouped(yv, pv, sc, min_n=30)
            res[name] = b_
        out[mname] = res
    return out


def rows_of(level: str, model: str, res: dict) -> list[dict]:
    rows = []
    for name, d in res.items():
        if not isinstance(d, dict) or 'R2' not in d:
            continue
        rows.append({'level': level, 'model': model, 'response': name, 'n': d.get('n'), 'R2': d.get('R2'), 'RMSE': d.get('RMSE'),
                     'nRMSE': d.get('nRMSE'), 'R2_dir': d.get('R2_dir'), 'bias': d.get('bias'),
                     'scene_R2_median': (d.get('per_scene') or {}).get('R2_median'),
                     'scene_R2_q25': (d.get('per_scene') or {}).get('R2_q25'), 'scene_R2_q75': (d.get('per_scene') or {}).get('R2_q75')})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 点级留一视角精度与栅格化多尺度精度')
    ap.add_argument('--config', required=True)
    ap.add_argument('--models', default='PDR,geometry_response', help='逗号分隔模型；final=PDR；包含PDR时写入独立子目录')
    ap.add_argument('--cells', default='0.25,0.5,1,2,5')
    ap.add_argument('--min-points', type=int, default=1, help='栅格内至少的可见点数')
    args = ap.parse_args()
    cfg, out_dir, log, t0 = setup(args.config, 'lovo', 'point_level', models=[m.strip() for m in args.models.split(',') if m.strip()])
    lc = cfg.get('lovo', {}) or {}
    min_train = int(lc.get('min_train_views', 3))
    ps, fv = clear_thresholds(cfg)
    data = load_observations(cfg['dirs']['observations'], clear_only=True, min_p_self=ps, min_f_valid=fv, log=log)
    rep, index_pairs = report_bands(data, cfg)
    prep = data.meta.get('prepare', {}) or {}
    x0, y0 = (prep.get('tile_origin_xy') or [float(np.min(data.units['x'])), float(np.min(data.units['y']))])[:2]
    n_pts = int(np.unique(data['unit']).size)
    log(f'点级观测 {data.n} 条，点 {n_pts} 个（分块 {len(prep.get("point_tiles_selected", []))} 个，支撑 {data.meta.get("support_m")} m），'
        f'场景 {len(data.scenes)}')
    summary = {'n_obs_clear': int(data.n), 'n_points': n_pts, 'support_m': data.meta.get('support_m'),
               'point_tiles_selected': prep.get('point_tiles_selected'), 'point_tile_fraction': prep.get('point_tile_fraction'),
               'tile_origin_xy': [x0, y0], 'min_train_views': min_train, 'cells_m': [float(c) for c in args.cells.split(',')],
               'min_points_per_cell': int(args.min_points)}
    rows = []
    t = time.time()
    r0 = M.lovo_predict(data, M.get_spec('view_mean'), min_train=min_train)
    iso = r0['iso']
    common = (r0['n_train'] >= min_train) & np.all(np.isfinite(iso), 1)
    del r0
    preds = {'view_mean': iso}
    for mname in [m_.strip() for m_ in args.models.split(',') if m_.strip()]:
        spec = M.get_spec(mname)
        tm = time.time()
        r = M.lovo_predict(data, spec, min_train=min_train, log=log)
        preds[spec['name']] = r['pred'].astype(np.float32)
        if spec.get('angular_residual'):
            preds[spec['name'] + '_global'] = r['pred_global'].astype(np.float32)
        common &= np.all(np.isfinite(r['pred']), 1)
        del r
        log(f'  {spec["name"]} LOVO 完成（{time.time() - tm:.0f}s）')
    summary['support'] = {'n_obs': int(common.sum()), 'n_points': int(np.unique(data['unit'][common]).size)}
    # ---- 1. 点级 ----
    summary['point'] = {}
    for mname, P in preds.items():
        ev = MET.evaluate(data, {'pred': P, 'iso': iso}, rep, index_pairs, mask=common)
        summary['point'][mname] = ev
        rows += rows_of('point', mname, ev)
        log(f'点级 {mname:<22}: ' + '  '.join(f'{k_}:{v_["R2"]:.3f}/{v_["R2_dir"]:.3f}' for k_, v_ in ev.items()
                                               if isinstance(v_, dict) and 'R2' in v_))
    save_json(summary, out_dir / 'point_level_summary.json')
    write_csv(pd.DataFrame(rows), out_dir / 'point_level_table.csv')
    # ---- 2. 栅格化多尺度 ----
    summary['raster'] = {}
    for c in summary['cells_m']:
        tc = time.time()
        res = raster_eval(data, preds, iso, common, rep, index_pairs, float(c), float(x0), float(y0), int(args.min_points))
        lab = f'{c:g} m'
        summary['raster'][lab] = res
        for mname in preds:
            rows += rows_of(f'raster {lab}', mname, res[mname])
        fin = [m_ for m_ in preds if m_ not in ('view_mean',) and not m_.endswith('_global')][:1]
        msg = '  '.join(f'{k_}:{v_["R2"]:.3f}/{v_["R2_dir"]:.3f}' for k_, v_ in res[fin[0]].items()
                        if isinstance(v_, dict) and 'R2' in v_) if fin else ''
        log(f'栅格 {lab}（格网×景 {res["_cells"]}，每格平均 {res["_mean_points_per_cell"]:.1f} 点）{fin[0] if fin else ""}：{msg}'
            f'（{time.time() - tc:.0f}s）')
        save_json(summary, out_dir / 'point_level_summary.json')
        write_csv(pd.DataFrame(rows), out_dir / 'point_level_table.csv')
    summary['runtime_s'] = float(time.time() - t0)
    save_json(summary, out_dir / 'point_level_summary.json')
    write_csv(pd.DataFrame(rows), out_dir / 'point_level_table.csv')
    log(f'完成 → {out_dir}（{time.time() - t0:.0f}s）')


if __name__ == '__main__':
    main()
