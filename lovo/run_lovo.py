# -*- coding: utf-8 -*-
"""Whole-scene leave-one-view-out validation for the configured spectral bands.

The PDR model and the same-point training mean use identical held-out views.
The optional spatial folds withhold training tiles from the shared fit. The
multiscale check refits each support size that has a prepared observation table.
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
from hdrf.runtime import report_bands, clear_thresholds, save_json, setup, tile_folds, write_csv


def table_rows(exp: str, res: dict) -> list[dict]:
    rows = []
    for name, d in res.items():
        if not isinstance(d, dict) or 'R2' not in d:
            continue
        rows.append({'experiment': exp, 'response': name, 'n': d.get('n'), 'R2': d.get('R2'), 'RMSE': d.get('RMSE'),
                     'nRMSE': d.get('nRMSE'), 'bias': d.get('bias'), 'R2_dir': d.get('R2_dir'), 'corr_dir': d.get('corr_dir'),
                     'scene_R2_median': d.get('per_scene', {}).get('R2_median'),
                     'scene_R2_q25': d.get('per_scene', {}).get('R2_q25'), 'scene_R2_q75': d.get('per_scene', {}).get('R2_q75'),
                     'tile_R2_median': d.get('per_tile', {}).get('R2_median')})
    return rows


def checkpoint(summary: dict, rows: list, out_dir) -> None:
    """每完成一部分就写一次结果（中途出错时已完成的部分不会丢失）。"""
    save_json(summary, out_dir / 'lovo_summary.json')
    write_csv(pd.DataFrame(rows), out_dir / 'lovo_table.csv')


def main() -> None:
    ap = argparse.ArgumentParser(description='hpf_v1 留一视角验证')
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', default=None, help='默认取reconstruction.model；final=PDR，写入PDR子目录')
    ap.add_argument('--stride', type=int, default=1, help='按单元号抽稀（调试用）')
    ap.add_argument('--skip-spatial', action='store_true')
    ap.add_argument('--skip-multiscale', action='store_true')
    args = ap.parse_args()
    cfg, out_dir, log, t0 = setup(args.config, 'lovo', 'run_lovo', models=[args.model])
    lc = cfg.get('lovo', {}) or {}
    min_train = int(lc.get('min_train_views', 3))
    n_sf = int(lc.get('spatial_block_folds', 5))
    seed = int(lc.get('seed', 20261023))
    spec = M.get_spec(args.model or (cfg.get('reconstruction', {}) or {}).get('model', 'final'))
    ps, fv = clear_thresholds(cfg)
    data = load_observations(cfg['dirs']['observations'], clear_only=True, min_p_self=ps, min_f_valid=fv,
                             unit_stride=args.stride, log=log)
    rep, index_pairs = report_bands(data, cfg)
    log(f'清晰观测 {data.n} 条，单元 {np.unique(data["unit"]).size} 个，场景 {len(data.scenes)}；模型 {spec["name"]}：{spec["desc"]}')
    illum = M.unit_strata(data.units, 'illumination')[data['unit']]
    groups_fn = lambda ntr: {
        'by_n_train': (np.digitize(ntr, [3, 6, 11, 21]), {1: '3-5', 2: '6-10', 3: '11-20', 4: '>20'}),
        'by_illumination': (illum, {0: 'shaded', 1: 'partial', 2: 'sunlit'}),
    }
    summary = {'model': spec, 'n_obs_clear': int(data.n), 'n_units': int(np.unique(data['unit']).size),
               'n_scenes': len(data.scenes), 'min_train_views': min_train, 'bands': data.band_names,
               'clear_thresholds': {'p_self': ps, 'f_valid': fv}}
    rows = []

    # ---------- 1–3. 标准 LOVO（最终模型与各向同性基线） ----------
    t = time.time()
    res_iso = M.lovo_predict(data, M.get_spec('view_mean'), min_train=min_train)
    res = M.lovo_predict(data, spec, min_train=min_train, log=log)
    common = np.all(np.isfinite(res['pred']), 1) & np.all(np.isfinite(res_iso['pred']), 1) & (res['n_train'] >= min_train)
    summary['lovo'] = MET.evaluate(data, res, rep, index_pairs, groups_fn(res['n_train']), mask=common)
    summary['lovo_isotropic_baseline'] = MET.evaluate(data, res_iso, rep, index_pairs, mask=common)
    summary['lovo_support'] = {'n_obs': int(common.sum()), 'n_units': int(np.unique(data['unit'][common]).size)}
    rows += table_rows('LOVO_' + spec['name'], summary['lovo'])
    rows += table_rows('LOVO_view_mean', summary['lovo_isotropic_baseline'])
    # 逐景表
    ps_rows = []
    Y = data['y'].astype(np.float64)
    k = data['k'].astype(np.int64)
    for kk_, sid in enumerate(data.scenes):
        s = common & (k == kk_)
        if s.sum() < 50:
            continue
        row = {'scene_id': sid, 'n': int(s.sum()), 'view_zenith_deg_median': float(np.median(data['vza'][s])),
               'phase_angle_deg_median': float(np.degrees(np.arccos(np.median(data['cos_phase'][s]))))}
        for j in rep:
            nm_ = data.band_names[j]
            row[f'{nm_}_R2'] = MET.basic(Y[s, j], res['pred'][s, j])['R2']
            row[f'{nm_}_R2_iso'] = MET.basic(Y[s, j], res_iso['pred'][s, j])['R2']
            # 场景级方向偏差（应用：单景制图相对多视角平均的系统偏差）：未校正 = 观测 − 训练视角平均；校正后 = 观测 − 模型预测
            row[f'{nm_}_relbias_uncorrected'] = float(np.mean(Y[s, j] - res_iso['pred'][s, j]) / np.mean(Y[s, j]))
            row[f'{nm_}_relbias_model'] = float(np.mean(Y[s, j] - res['pred'][s, j]) / np.mean(Y[s, j]))
        for name, pair in index_pairs.items():
            observed = MET.normalized_difference(Y[s], *pair)
            predicted = MET.normalized_difference(res['pred'][s], *pair)
            baseline = MET.normalized_difference(res_iso['pred'][s], *pair)
            row[f'{name}_R2'] = MET.basic(observed, predicted)['R2']
            row[f'{name}_bias_uncorrected'] = float(np.nanmean(observed - baseline))
            row[f'{name}_bias_model'] = float(np.nanmean(observed - predicted))
        ps_rows.append(row)
    psdf = pd.DataFrame(ps_rows)
    write_csv(psdf, out_dir / 'lovo_per_scene.csv')
    # 场景级方向偏差汇总：各景平均偏差的绝对值（中位数、最大值）与随相位角的相关
    sb = {}
    for col in [c for c in psdf.columns if c.endswith('_uncorrected')]:
        base_ = col[:-len('_uncorrected')]
        u_, m_ = psdf[col].to_numpy(float), psdf[base_ + '_model'].to_numpy(float)
        sb[base_] = {'median_abs_uncorrected': float(np.nanmedian(np.abs(u_))), 'max_abs_uncorrected': float(np.nanmax(np.abs(u_))),
                     'median_abs_model': float(np.nanmedian(np.abs(m_))), 'max_abs_model': float(np.nanmax(np.abs(m_))),
                     'corr_with_phase_angle_uncorrected': float(np.corrcoef(u_, psdf['phase_angle_deg_median'])[0, 1])}
    summary['scene_bias'] = sb
    summary['scene_bias']['_definition'] = ('每景全部评价观测的平均偏差。未校正：观测 − 该单元训练视角平均（相当于直接用单景影像制图相对'
                                            '多视角平均的系统偏差，反射率为相对偏差）；模型：观测 − 留一视角预测')
    rows += [{'experiment': 'SceneBias_uncorrected', 'response': k_, 'R2': None, 'RMSE': v_['median_abs_uncorrected'],
              'bias': v_['max_abs_uncorrected']} for k_, v_ in sb.items() if isinstance(v_, dict)]
    rows += [{'experiment': 'SceneBias_model', 'response': k_, 'R2': None, 'RMSE': v_['median_abs_model'],
              'bias': v_['max_abs_model']} for k_, v_ in sb.items() if isinstance(v_, dict)]
    log(f'LOVO 完成（{time.time() - t:.0f}s）')
    for name, d in sb.items():
        if isinstance(d, dict):
            log(f'  场景级偏差 {name:>6}: |偏差| 中位 {d["median_abs_uncorrected"]:.4f} → {d["median_abs_model"]:.4f}，'
                f'最大 {d["max_abs_uncorrected"]:.4f} → {d["max_abs_model"]:.4f}（未校正偏差与相位角相关 {d["corr_with_phase_angle_uncorrected"]:.2f}）')
    for name, d in summary['lovo'].items():
        log(f'  {name:>6}: R2 {d["R2"]:.3f}  RMSE {d["RMSE"]:.4f}  R2_dir {d["R2_dir"]:.3f}  '
            f'逐景R2中位 {d["per_scene"].get("R2_median", float("nan")):.3f}  | 各向同性 R2 {summary["lovo_isotropic_baseline"][name]["R2"]:.3f}')
    checkpoint(summary, rows, out_dir)

    if not args.skip_spatial:
        # ---------- 4. 空间分块 LOVO ----------
        t = time.time()
        uf = tile_folds(data.units, n_sf, seed)
        res_sb = M.lovo_predict(data, spec, tile_fold=uf, n_folds_space=n_sf, min_train=min_train, log=log)
        m_sb = common & np.all(np.isfinite(res_sb['pred']), 1)
        summary['sb_lovo'] = MET.evaluate(data, res_sb, rep, index_pairs, mask=m_sb)
        summary['sb_lovo']['_folds'] = n_sf
        rows += table_rows('SB-LOVO_' + spec['name'], summary['sb_lovo'])
        log(f'空间分块 LOVO 完成（{n_sf} 折，{time.time() - t:.0f}s）')
        for name, d in summary['sb_lovo'].items():
            if isinstance(d, dict) and 'R2' in d:
                log(f'  {name:>6}: R2 {d["R2"]:.3f}  R2_dir {d["R2_dir"]:.3f}')
        checkpoint(summary, rows, out_dir)

        del res_sb
    del res_iso, Y
    if not args.skip_multiscale:
        # ---------- 7. 多尺度 LOVO：点级（0.10 m）→ 原生像元（0.25 m）→ 枝叶团 / 树冠尺度（0.5–2 m） ----------
        from opf_hsi.common import observation_dir, support_scales
        t = time.time()
        strides = {round(float(k_), 2): int(v_) for k_, v_ in (lc.get('scale_unit_stride') or {}).items()}
        models_ms = [spec['name']] + [m_ for m_ in (lc.get('multiscale_models') or ['geometry_response'])
                                      if m_ not in (spec['name'], 'view_mean')]
        summary['multiscale'] = {}
        base_s = float(data.meta['support_m'])
        for s_ in support_scales(cfg):
            od = observation_dir(cfg, s_)
            if not (od / 'observations_meta.json').exists():
                log(f'多尺度：缺少 {od}，跳过')
                continue
            st_ = strides.get(round(float(s_), 2), 1) * max(1, int(args.stride))
            if abs(float(s_) - base_s) < 1e-9 and st_ == max(1, int(args.stride)):
                d_s = data
            else:
                d_s = load_observations(od, clear_only=True, min_p_self=ps, min_f_valid=fv, unit_stride=st_, log=log)
            rep_s, pairs_s = report_bands(d_s, cfg)
            r0 = M.lovo_predict(d_s, M.get_spec('view_mean'), min_train=min_train)
            com = (r0['n_train'] >= min_train) & np.all(np.isfinite(r0['pred']), 1)
            key = f'{float(s_):.2f}'
            summary['multiscale'][key] = {'n_obs_clear': int(d_s.n), 'n_units': int(np.unique(d_s['unit']).size),
                                          'n_eval': int(com.sum()), 'unit_stride': st_}
            ev0 = MET.evaluate(d_s, {'pred': r0['pred'], 'iso': r0['iso']}, rep_s, pairs_s, mask=com)
            summary['multiscale'][key]['view_mean'] = ev0
            rows += table_rows(f'MultiScale_{key}m_view_mean', ev0)
            msg = []
            for mname in models_ms:
                if mname == spec['name'] and d_s is data:
                    r = res                       # 基础尺度：直接用第 1 部分的 LOVO 结果
                else:
                    r = M.lovo_predict(d_s, M.get_spec(mname), min_train=min_train)
                m_ = com & np.all(np.isfinite(r['pred']), 1)
                ev = MET.evaluate(d_s, {'pred': r['pred'], 'iso': r0['iso']}, rep_s, pairs_s, mask=m_)
                summary['multiscale'][key][mname] = ev
                rows += table_rows(f'MultiScale_{key}m_{mname}', ev)
                if mname == spec['name']:
                    msg = [f'{nm_}:{d_["R2"]:.3f}/{d_["R2_dir"]:.3f}' for nm_, d_ in ev.items() if isinstance(d_, dict) and 'R2' in d_]
                if r is not res:
                    del r
            log(f'多尺度 {key} m（单元 {summary["multiscale"][key]["n_units"]}，评价观测 {int(com.sum())}）'
                f'{spec["name"]} R2/R2_dir：' + '  '.join(msg) + '  | 各向同性 R2 '
                + '  '.join(f'{nm_}:{d_["R2"]:.3f}' for nm_, d_ in ev0.items() if isinstance(d_, dict) and 'R2' in d_))
            save_json(summary, out_dir / 'lovo_summary.json')
            write_csv(pd.DataFrame(rows), out_dir / 'lovo_table.csv')
            if d_s is not data:
                del d_s
            del r0
        log(f'多尺度 LOVO 完成（{time.time() - t:.0f}s）')

    summary['runtime_s'] = float(time.time() - t0)
    save_json(summary, out_dir / 'lovo_summary.json')
    write_csv(pd.DataFrame(rows), out_dir / 'lovo_table.csv')
    log(f'完成 → {out_dir}（{time.time() - t0:.0f}s）')


if __name__ == '__main__':
    main()
