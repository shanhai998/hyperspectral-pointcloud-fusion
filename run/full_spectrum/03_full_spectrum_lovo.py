# Shared numerical engine for whole-scene LOVO. The PDR study entry is run/pdr/01_run_pdr_full_spectrum.py.
# -*- coding: utf-8 -*-
"""Strict full-frame LOVO for the complete physical spectrum, point and 1 m only.

Edit SETTINGS below and run this file. Global sufficient statistics are streamed
by complete point histories. The original GLU local estimator receives ALL bands
together: its robust nugget is coupled across bands and must not be band-batched.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths


import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import csv
import gc
import hashlib
import json
import shutil
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from threadpoolctl import threadpool_limits

# ------------------------- editable settings -------------------------------
PROJECT = hpf_paths.CODE_ROOT
MODEL_NAME = 'GLU'  # Historical suite owns the GLU output/cache paths.
INPUT_MANIFEST = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha/observations/manifest.json')
OUTPUT = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha/lovo')
CACHE_ROOT = (hpf_paths.CACHE_ROOT / 'hpf_full_spectrum/1ha/lovo')
KEEP_CACHE = False
DEFER_CACHE_CLEANUP = False  # The PDR entry defers cleanup until its final mask is written.
WORKERS = 12
GLOBAL_WORKERS = 12
LOCAL_BACKEND = 'auto'  # full_spectrum_gpu.py when available, otherwise CPU.
LOCAL_WORKERS = 12
GLOBAL_UNITS_PER_CHUNK = 512
LOCAL_UNITS_PER_CHUNK = 128
GPU_UNITS_PER_CHUNK = 2048
PREFETCH_READERS = 4
PREFETCH_BLOCKS = 4
SUMMARY_WORKERS = 6
SUMMARY_CHUNK_ROWS = 32768
MIN_TRAIN_VIEWS = 3
MIN_P_SELF = 0.5
MIN_F_VALID = 0.9
SCATTER_SAMPLE_SIZE = 120_000
HISTOGRAM_BINS = 192
RANDOM_SEED = 20261027
VERIFY_BEFORE_RUN = True
# ---------------------------------------------------------------------------
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT / 'reconstruction'))
from hdrf import model as M
from hdrf.history import model_specs as HISTORY
from hdrf import metrics as MET
from hdrf.data import ObsData, add_view_terms

ORIGINAL_INTERP_RESIDUALS = M.interp_residuals
ORIGINAL_APPLY_LOCAL = M.apply_local
BACKEND_APPLY_LOCAL = ORIGINAL_APPLY_LOCAL


def configure_backend():
    global BACKEND_APPLY_LOCAL, LOCAL_WORKERS, LOCAL_UNITS_PER_CHUNK, predict_history
    global GLOBAL_WORKERS, global_contribution
    backend = 'cpu'
    if LOCAL_BACKEND != 'cpu':
        try:
            import full_spectrum_gpu
            if not full_spectrum_gpu.available():
                if LOCAL_BACKEND == 'cuda':
                    raise RuntimeError('The selected Python runtime cannot execute CUDA on this GPU.')
                raise ModuleNotFoundError('A compatible CUDA runtime is unavailable; using CPU.')
            BACKEND_APPLY_LOCAL = full_spectrum_gpu.apply_local
            if hasattr(full_spectrum_gpu, 'predict_history'):
                predict_history = full_spectrum_gpu.predict_history
            if hasattr(full_spectrum_gpu, 'global_contribution'):
                global_contribution = full_spectrum_gpu.global_contribution
                GLOBAL_WORKERS = 1
            LOCAL_WORKERS = 1
            LOCAL_UNITS_PER_CHUNK = GPU_UNITS_PER_CHUNK
            backend = 'cuda'
        except ModuleNotFoundError:
            if LOCAL_BACKEND == 'cuda':
                raise
    M.apply_local = BACKEND_APPLY_LOCAL
    M.interp_residuals = joint_band_kriging
    log(f'Local backend: {backend}; workers={LOCAL_WORKERS}, units/block={LOCAL_UNITS_PER_CHUNK}')
    return backend


def joint_band_kriging(rho, ang, ww, has, params, Vtr=None, Gtr=None,
                       g_t=None, nug_mult=None, Dtr=None, d_t=None):
    """Exact current-GLU kriging with one joint band contraction.

    The reference loops over bands after solving the SAME covariance system.
    This function performs that last contraction jointly; it changes neither
    neighbours, covariance, robust nugget, solve, nor residuals. Other model
    parameterizations use the untouched project implementation.
    """
    if (params.get('method') != 'kriging' or params.get('cov') != 'm32'
            or M.needs_phase(params) or Dtr is not None
            or np.size(params.get('theta0_deg', 20)) != 1
            or np.size(params.get('nugget', .3)) != 1):
        return ORIGINAL_INTERP_RESIDUALS(rho, ang, ww, has, params, Vtr, Gtr, g_t,
                                        nug_mult=nug_mult, Dtr=Dtr, d_t=d_t)
    n, K, B = rho.shape
    m = min(int(params.get('m_nearest', 12)), K)
    tc = float(np.radians(np.asarray(params.get('theta0_deg', 8.0), np.float64)))
    et = float(params.get('nugget', 1.0))
    d2 = ang.astype(np.float32) ** 2
    idx = np.argpartition(np.where(has, d2, np.inf), m - 1, axis=1)[:, :m]
    hs = np.take_along_axis(has, idx, 1)
    dt2 = np.where(hs, np.take_along_axis(d2, idx, 1).astype(np.float64), 0)
    wsel = np.take_along_axis(ww, idx, 1).astype(np.float64)
    row = np.arange(n)[:, None]
    Vs = Vtr[row, idx].astype(np.float64)
    rs = rho[row, idx].astype(np.float64)
    djl2 = np.arccos(np.clip(np.einsum('nmd,npd->nmp', Vs, Vs), -1, 1)) ** 2
    def covariance(t2):
        z = np.sqrt(3.0 * t2) / tc
        return (1 + z) * np.exp(-z)
    C, ct = covariance(djl2), covariance(dt2)
    power = float(params.get('w_power', 1.0))
    wfac = (np.maximum(wsel / float(params.get('w_ref', .6)), 1e-3) ** power
            if power != 0 else np.ones_like(wsel))
    if nug_mult is not None:
        wfac /= np.take_along_axis(nug_mult, idx, 1).astype(np.float64)
    eye = np.eye(m)[None]
    C = C + eye * (et / np.maximum(wfac, 1e-6))[:, :, None]
    missing = ~hs
    C = np.where(missing[:, :, None] | missing[:, None, :], 0, C) + eye * missing[:, :, None]
    ct = np.where(hs, ct, 0)
    alpha = np.linalg.solve(C, ct[:, :, None])[:, :, 0]
    return np.einsum('nm,nmb->nb', alpha, rs, optimize=False).astype(np.float32)


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temp = path.with_suffix('.tmp.npz')
    np.savez(temp, **arrays)
    os.replace(temp, path)


def mmap_array(path, dtype, shape, mode='w+'):
    return np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)


def fingerprint(manifest):
    source = PROJECT / 'reconstruction' / 'hdrf' / 'model.py'
    scale = manifest['scales']['s0.01']
    paths = [scale['units_npz'], scale['metadata_path']]
    for scene in scale['scenes']:
        paths += [scene['geometry_npz'], scene['values_npy']]
    files = [(str(Path(p).resolve()), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths]
    stable = {'schema': manifest.get('schema'), 'wavelengths_nm': manifest['wavelengths_nm'],
              'scenes': [s['scene_id'] for s in scale['scenes']], 'files': files,
              'engine_version': 1, 'scope': scale.get('point_tile_fraction')}
    return hashlib.sha256((json.dumps(stable, sort_keys=True) +
                           source.read_text(encoding='utf-8') +
                           json.dumps([MIN_TRAIN_VIEWS, MIN_P_SELF, MIN_F_VALID,
                                       GLOBAL_UNITS_PER_CHUNK, LOCAL_UNITS_PER_CHUNK])).encode()).hexdigest()


def check_spec(spec):
    if (spec['name'] != 'GLU' or spec['form'] != 'linear' or spec.get('irradiance')
            or spec.get('strata') or spec.get('modifiers')):
        raise ValueError('This exact fast path is for the current linear GLU without irradiance/structure modifiers.')
    ar = spec['angular_residual']
    if ar.get('pool', 0) or ar.get('drift') or M.needs_phase(ar):
        raise ValueError('Model configuration changed; pooled/drift/phase variants require a reviewed implementation.')


def global_contribution(Y, X, W):
    """Per-heldout-frame normal equations, summed over this block of units.

    Missing observations have exactly zero weight. A frame is removed from every
    unit before either the unit level or global coefficients are fitted. Units
    with fewer than MIN_TRAIN_VIEWS still contribute to the global normal system,
    as in M.lovo_predict; that threshold gates evaluation predictions only.
    """
    Y = np.asarray(Y, np.float64)
    X = np.asarray(X, np.float64)
    W = np.asarray(W, np.float64)
    U, K, B = Y.shape
    q = X.shape[2]
    sw = W.sum(1)
    sx = np.einsum('uk,ukq->uq', W, X)
    sy = np.einsum('uk,ukb->ub', W, Y)
    sxx = np.einsum('uk,ukq,ukr->uqr', W, X, X, optimize=True)
    sxy = np.einsum('uk,ukq,ukb->uqb', W, X, Y, optimize=True)
    G = np.zeros((K, B, q, q), np.float64)
    h = np.zeros((K, B, q), np.float64)
    for k in range(K):
        wk, xk, yk = W[:, k], X[:, k], Y[:, k]
        sw1 = sw - wk
        sx1 = sx - wk[:, None] * xk
        sy1 = sy - wk[:, None] * yk
        denom = np.maximum(sw1, 1e-300)
        xb, yb = sx1 / denom[:, None], sy1 / denom[:, None]
        xx = sxx - wk[:, None, None] * xk[:, :, None] * xk[:, None, :] - sx1[:, :, None] * xb[:, None, :]
        xy = sxy - wk[:, None, None] * xk[:, :, None] * yk[:, None, :] - sx1[:, :, None] * yb[:, None, :]
        xx[sw1 <= 0] = 0
        xy[sw1 <= 0] = 0
        # This matrix multiplication replaces 164 repeated q-by-q array scans.
        G[k] = ((yb * yb).T @ xx.reshape(U, q * q)).reshape(B, q, q)
        h[k] = np.einsum('ub,uqb->bq', yb, xy, optimize=True)
    return G, h


def unit_history(rows, Y, X, W, V):
    has = rows >= 0
    idx = np.where(has, rows, 0)
    return (Y[idx], X[idx], np.where(has, W[idx], 0).astype(np.float32),
            V[idx], has)


def ordered_prefetch(function, items, workers=4, max_pending=4):
    """Bounded CPU-only preparation; yield original order to one GPU consumer.

    At most max_pending prepared blocks remain queued. GPU/model calls belong
    only in the consumer. Pending reads are cancelled if the consumer fails.
    """
    iterator=iter(items)
    with ThreadPoolExecutor(max_workers=max(1,int(workers))) as pool:
        pending=deque()
        try:
            for _ in range(max(1,int(max_pending))):
                try:item=next(iterator)
                except StopIteration:break
                pending.append(pool.submit(function,item))
            while pending:
                result=pending.popleft().result()
                try:item=next(iterator)
                except StopIteration:pass
                else:pending.append(pool.submit(function,item))
                yield result
        finally:
            for future in pending:future.cancel()


def predict_history(Y, X, W, V, has, beta, spec):
    """Return per-unit/per-frame predictions, isotropic baselines, train counts.

    The local call is the original project's apply_local, not a replacement.
    It sees all physical bands jointly and only training views in every fold.
    """
    U, K, B = Y.shape
    P = np.full((U, K, B), np.nan, np.float32)
    I = np.full_like(P, np.nan)
    nt = np.zeros((U, K), np.int16)
    W64, X64, Y64 = W.astype(np.float64), X.astype(np.float64), Y.astype(np.float64)
    sw = W64.sum(1)
    sx = np.einsum('uk,ukq->uq', W64, X64)
    sy = np.einsum('uk,ukb->ub', W64, Y64)
    for k in range(K):
        ntrain = has.sum(1) - has[:, k]
        sw1 = sw - W64[:, k]
        good = has[:, k] & (ntrain >= MIN_TRAIN_VIEWS) & (sw1 > 1e-12)
        u = np.flatnonzero(good)
        if not u.size:
            continue
        xb = (sx[u] - W64[u, k, None] * X64[u, k]) / sw1[u, None]
        yb = (sy[u] - W64[u, k, None] * Y64[u, k]) / sw1[u, None]
        pr = (yb * (1 + (X64[u, k] - xb) @ beta[k].T)).astype(np.float32)
        I[u, k] = yb
        nt[u, k] = ntrain[u]
        if not spec.get('angular_residual'):
            P[u,k] = pr
            continue
        ht = has[u].copy()
        ht[:, k] = False
        wt = np.where(ht, W[u], 0).astype(np.float32)
        # Preserve original float32 reduction order for the local level.
        yk, xk, vt = Y[u], X[u], V[u]
        swt = wt.sum(1)
        ybar = np.einsum('nk,nkb->nb', wt, yk) / np.maximum(swt, 1e-12)[:, None]
        xbar = np.einsum('nk,nkq->nq', wt, xk) / np.maximum(swt, 1e-12)[:, None]
        gamma32 = beta[k].astype(np.float32)
        v = np.einsum('nkq,bq->nkb', xk - xbar[:, None, :], gamma32, optimize=True)
        fit = ybar[:, None, :] * (1 + v)
        ang = np.arccos(np.clip(np.einsum('nd,nkd->nk', V[u, k], vt), -1, 1)).astype(np.float32)
        corrected = M.apply_local(pr.astype(np.float64), yk, fit, ang, wt, ht, vt, spec['angular_residual'])
        finite = np.all(np.isfinite(corrected), 1)
        P[u, k] = np.where(finite[:, None], corrected, pr)
    return P, I, nt


def prepare(manifest, cache, output, spec):
    scale = manifest['scales']['s0.01']
    scenes = scale['scenes']
    units_path = Path(scale['units_npz'])
    with np.load(units_path) as z:
        units = {key: z[key] for key in z.files}
    meta = json.loads(Path(scale['metadata_path']).read_text(encoding='utf-8'))
    B, K = len(manifest['wavelengths_nm']), len(scenes)
    marker = cache / 'prepared.json'
    if not marker.exists():
        counts = []
        for k, scene in enumerate(scenes):
            values = np.load(scene['values_npy'], mmap_mode='r')
            with np.load(scene['geometry_npz']) as z:
                clear = (z['p_self'] >= MIN_P_SELF) & (z['f_valid'] >= MIN_F_VALID)
            for a in range(0, values.shape[0], 100_000):
                clear[a:a + 100_000] &= np.all(np.isfinite(values[a:a + 100_000]), 1)
            ix = np.flatnonzero(clear)
            np.save(cache / f'selected_rows_{k:03d}.npy', ix)
            counts.append(int(ix.size))
            log(f'Clear observation selection {k + 1}/{K}: {ix.size:,}')
        N = sum(counts)
        U, q = len(units['n_points']), len(spec['terms'])
        arrays = {
            'observed': mmap_array(cache / 'observed.npy', 'float32', (N, B)),
            'X': mmap_array(cache / 'X.npy', 'float32', (N, q)),
            'W': mmap_array(cache / 'W.npy', 'float32', (N,)),
            'V': mmap_array(cache / 'V.npy', 'float32', (N, 3)),
            'rows': mmap_array(cache / 'rows.npy', 'int32', (U, K)),
            'unit': mmap_array(output / 'point_unit.npy', 'int32', (N,)),
            'scene': mmap_array(output / 'point_scene.npy', 'int16', (N,)),
            'source_row': mmap_array(output / 'point_source_row.npy', 'int32', (N,)),
        }
        arrays['rows'][:] = -1
        offset = 0
        for k, scene in enumerate(scenes):
            ix = np.load(cache / f'selected_rows_{k:03d}.npy')
            values = np.load(scene['values_npy'], mmap_mode='r')
            with np.load(scene['geometry_npz']) as z:
                columns = {key: z[key] for key in z.files if key not in ('vals',)}
            for a in range(0, ix.size, 100_000):
                take = ix[a:a + 100_000]
                sl = slice(offset + a, offset + a + len(take))
                unit = columns['unit'][take].astype(np.int32)
                if np.unique(unit).size != unit.size or np.any(arrays['rows'][unit, k] >= 0):
                    raise ValueError('Duplicate point-frame rows: strict history indexing would be ambiguous.')
                cols = {key: v[take] for key, v in columns.items()
                        if np.ndim(v) and len(v) == len(columns['unit'])}
                cols['k'] = np.full(len(take), k, np.int16)
                cols['mu_v'] = np.clip(cols['vz'], -1, 1).astype(np.float32)
                for dst, old in [('f_sun_ctx', 'f_sun_s1.00'), ('f_sun_small', 'f_sun_s0.10'), ('f_sun_mid', 'f_sun_s0.50')]:
                    if dst not in cols and old in cols:
                        cols[dst] = cols[old]
                add_view_terms(cols, units, unit)
                arrays['observed'][sl] = values[take]
                arrays['X'][sl] = M.design(cols, spec, units, np.empty(K), np.empty(K)).astype(np.float32)
                arrays['W'][sl] = cols['w']
                arrays['V'][sl] = np.column_stack([cols[c] for c in ('vx', 'vy', 'vz')])
                arrays['rows'][unit, k] = np.arange(sl.start, sl.stop)
                arrays['unit'][sl] = unit
                arrays['scene'][sl] = k
                arrays['source_row'][sl] = take
            offset += ix.size
            log(f'Prepared spectra and model geometry {k + 1}/{K}')
        for arr in arrays.values():
            arr.flush()
        del arrays
        atomic_json(marker, {'n_observations': N, 'n_units': U, 'n_scenes': K,
                             'n_bands': B, 'counts': counts})
    arrays = {key: np.load(cache / f'{key}.npy', mmap_mode='r')
              for key in ('observed', 'X', 'W', 'V', 'rows')}
    return arrays, units, meta, json.loads(marker.read_text(encoding='utf-8'))


def fit_global(arrays, cache, spec):
    saved = cache / 'global_checkpoint.npz'
    R, Y, X, W, V = [arrays[k] for k in ('rows', 'observed', 'X', 'W', 'V')]
    U, K = R.shape
    B, q = Y.shape[1], X.shape[1]
    start, G, h = 0, np.zeros((K, B, q, q)), np.zeros((K, B, q))
    if saved.exists():
        with np.load(saved) as z:
            start, G, h = int(z['next_unit']), z['G'], z['h']
        log(f'Resume global normal equations at unit {start:,}/{U:,}')
    def batch(a, b):
        yy, xx, ww, _, _ = unit_history(R[a:b], Y, X, W, V)
        return global_contribution(yy, xx, ww)
    wave_units = GLOBAL_UNITS_PER_CHUNK * WORKERS * 4
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=GLOBAL_WORKERS) as pool:
        for wave in range(start, U, wave_units):
            stop = min(U, wave + wave_units)
            jobs = [pool.submit(batch, a, min(a + GLOBAL_UNITS_PER_CHUNK, stop))
                    for a in range(wave, stop, GLOBAL_UNITS_PER_CHUNK)]
            # Submission order makes checkpoint sums deterministic.
            for future in jobs:
                g, hh = future.result()
                G += g
                h += hh
            atomic_npz(saved, next_unit=stop, G=G, h=h)
            log(f'Global full-frame LOVO normal equations: {stop:,}/{U:,} units')
    beta = np.stack([M._solve(G[k], h[k], spec['ridge_rel']) for k in range(K)])
    np.save(cache / 'beta.npy', beta)
    return beta


def run_predictions(arrays, beta, cache, output, spec):
    R, Y, X, W, V = [arrays[k] for k in ('rows', 'observed', 'X', 'W', 'V')]
    U, K = R.shape
    N, B = Y.shape
    outputs = [('point_predicted.npy', output, 'float32', (N, B)),
               ('isotropic.npy', cache, 'float32', (N, B)),
               ('point_n_train.npy', output, 'int16', (N,))]
    pred, iso, ntrain = [mmap_array(root / name, dtype, shape, 'r+' if (root / name).exists() else 'w+')
                        for name, root, dtype, shape in outputs]
    chunks = list(range(0, U, LOCAL_UNITS_PER_CHUNK))
    done_path = cache / 'local_done.npy'
    done = np.load(done_path) if done_path.exists() else np.zeros(len(chunks), bool)
    def prepare_batch(j):
        a, b = chunks[j], min(U, chunks[j] + LOCAL_UNITS_PER_CHUNK)
        rows = R[a:b]
        yy, xx, ww, vv, has = unit_history(rows, Y, X, W, V)
        return j,rows,yy,xx,ww,vv,has
    def consume_batch(prepared):
        j,rows,yy,xx,ww,vv,has=prepared
        p, i, nt = predict_history(yy, xx, ww, vv, has, beta, spec)
        flat = rows[has]
        pred[flat], iso[flat], ntrain[flat] = p[has], i[has], nt[has]
        return j
    def batch(j):
        return consume_batch(prepare_batch(j))
    def checkpoint():
        pred.flush();iso.flush();ntrain.flush()
        temp = done_path.with_name('local_done.tmp.npy')
        np.save(temp,done);os.replace(temp,done_path)
        log(f'Local full-spectrum GLU: {done.sum():,}/{len(done):,} unit blocks')
    pending = np.flatnonzero(~done).tolist()
    wave_size = LOCAL_WORKERS * 8
    if LOCAL_WORKERS==1 and PREFETCH_READERS>0:
        # Disk gathers run ahead while the sole consumer predicts and flushes.
        # Target block boundaries, arithmetic order and checkpoint frequency
        # remain identical to the previous one-worker path.
        completed=0
        with threadpool_limits(limits=1):
            for prepared in ordered_prefetch(prepare_batch,pending,PREFETCH_READERS,PREFETCH_BLOCKS):
                done[consume_batch(prepared)]=True;completed+=1
                if completed%wave_size==0 or completed==len(pending):checkpoint()
        return pred,iso,ntrain
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=LOCAL_WORKERS) as pool:
        for begin in range(0, len(pending), wave_size):
            for future in as_completed([pool.submit(batch, j) for j in pending[begin:begin + wave_size]]):
                done[future.result()] = True
            checkpoint()
    return pred, iso, ntrain


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sufficient_metrics(y, p, iso):
    """Additive, float64 moments; each response has its own finite-pair count."""
    good = np.isfinite(y) & np.isfinite(p) & np.isfinite(iso)
    yy, pp, ii = [np.where(good, a, 0.0) for a in (y, p, iso)]
    e, d, dp = pp - yy, yy - ii, pp - ii
    return np.stack([good.sum(0), yy.sum(0), (yy*yy).sum(0), (e*e).sum(0),
                     np.abs(e).sum(0), e.sum(0), d.sum(0), dp.sum(0),
                     (d*d).sum(0), (dp*dp).sum(0), (d*dp).sum(0)], axis=-1)


def finish_metrics(v):
    n, sy, sy2, sse, sae, se, sd, sp, sd2, sp2, sdp = v
    if n < 3:
        return {'n': int(n)}
    sst = sy2 - sy*sy/n
    vd, vp = sd2-sd*sd/n, sp2-sp*sp/n
    rmse = np.sqrt(max(sse/n, 0))
    return {'n': int(n), 'R2': float(1-sse/sst) if sst > 0 else np.nan,
            'RMSE': float(rmse), 'MAE': float(sae/n), 'bias': float(se/n),
            'mean_obs': float(sy/n), 'nRMSE': float(rmse/(sy/n)) if sy else np.nan,
            'R2_dir': float(1-sse/sd2) if sd2 > 0 else np.nan,
            'corr_dir': float((sdp-sd*sp/n)/np.sqrt(vd*vp)) if vd > 0 and vp > 0 else np.nan,
            'RMSE_iso': float(np.sqrt(max(sd2/n, 0)))}


def summary_inputs(arrays, units, manifest, pred, iso, ntrain, output, identity, cache):
    """Reuse only completed, aligned valid/sample outputs, including old runs.

    The old serial implementation flushed the entire valid map before writing
    its sample archive. A complete CRC-checked archive plus exact deterministic
    sampled row IDs provides a migration proof for that ordering. Current local
    checkpoints and input fingerprint must also match before adopting old files.
    """
    Y=arrays['observed'];N,B=Y.shape
    unit=np.load(output/'point_unit.npy',mmap_mode='r')
    scene=np.load(output/'point_scene.npy',mmap_mode='r')
    vp=output/'point_valid.npy';sp=output/'point_scatter_sample.npz'
    marker=cache/'inputs.json'
    def record(n_valid,sample):
        return {'identity':identity,'n_valid':int(n_valid),'sample_size':len(sample),
                'valid_bytes':vp.stat().st_size,'valid_mtime_ns':vp.stat().st_mtime_ns,
                'sample_bytes':sp.stat().st_size,'sample_mtime_ns':sp.stat().st_mtime_ns}
    if vp.exists() and sp.exists():
        try:
            valid=np.load(vp,mmap_mode='r')
            if valid.shape!=(N,) or valid.dtype!=np.dtype('bool'):
                raise ValueError('Invalid existing valid-map header.')
            with np.load(sp) as z:
                sample=z['observation_row']
                if not np.array_equal(z['wavelengths_nm'],manifest['wavelengths_nm']):
                    raise ValueError('Existing sample wavelength mismatch.')
            old=json.loads(marker.read_text()) if marker.exists() else None
            if old is not None and old==record(old['n_valid'],sample):
                log('Verified complete valid map and deterministic scatter sample; reuse.')
                return valid,sample,int(old['n_valid'])
            done=np.load(CACHE_ROOT/'local_done.npy',mmap_mode='r')
            if not done.size or not np.all(done):
                raise ValueError('Cannot adopt sample before every prediction checkpoint.')
            with zipfile.ZipFile(sp) as z:
                if z.testzip() is not None:
                    raise ValueError('Existing sample CRC failed.')
            chosen=np.flatnonzero(valid);n_valid=len(chosen)
            expected=np.sort(np.random.default_rng(RANDOM_SEED).choice(
                chosen,min(n_valid,SCATTER_SAMPLE_SIZE),replace=False))
            del chosen
            if not np.array_equal(sample,expected):
                raise ValueError('Existing sample does not match deterministic valid rows.')
            with np.load(sp) as z:
                if z['observed'].shape!=(len(sample),B) or z['predicted'].shape!=(len(sample),B):
                    raise ValueError('Existing sample shape mismatch.')
                take=np.linspace(0,len(sample)-1,min(64,len(sample)),dtype=int)
                if (not np.array_equal(z['unit'],unit[sample]) or
                        not np.array_equal(z['scene'],scene[sample]) or
                        not np.array_equal(z['n_train'],ntrain[sample]) or
                        not np.array_equal(z['observed'][take],Y[sample[take]],equal_nan=True) or
                        not np.array_equal(z['predicted'][take],pred[sample[take]],equal_nan=True)):
                    raise ValueError('Existing sample is not aligned to current inputs.')
            atomic_json(marker,record(n_valid,sample))
            log('Adopted completed serial valid/sample outputs after CRC, row and input checks.')
            return valid,sample,n_valid
        except (OSError,ValueError,KeyError,zipfile.BadZipFile) as error:
            mapped=locals().get('valid')
            if isinstance(mapped,np.memmap):
                mapped._mmap.close()
            valid=None
            log(f'Existing valid/sample verification failed; rebuild: {error}')
    valid=mmap_array(vp,'bool',(N,))
    for a in range(0,N,100_000):
        sl=slice(a,min(N,a+100_000))
        valid[sl]=(ntrain[sl]>=MIN_TRAIN_VIEWS)&np.all(np.isfinite(pred[sl]),1)&np.all(np.isfinite(iso[sl]),1)
    valid.flush()
    chosen=np.flatnonzero(valid);n_valid=len(chosen)
    sample=np.sort(np.random.default_rng(RANDOM_SEED).choice(
        chosen,min(n_valid,SCATTER_SAMPLE_SIZE),replace=False))
    del chosen
    sampled_unit=unit[sample]
    extra={name:units[name][sampled_unit] for name in
           ('x','y','z','sun_visibility','height_above_ground_m','tile_id') if name in units}
    tmp=sp.with_suffix('.tmp')
    with tmp.open('wb') as file:
        np.savez_compressed(file,observed=Y[sample],predicted=pred[sample],
            observation_row=sample,unit=sampled_unit,scene=scene[sample],n_train=ntrain[sample],
            view_zenith_deg=np.degrees(np.arccos(np.clip(arrays['V'][sample,2],-1,1))),
            wavelengths_nm=manifest['wavelengths_nm'],**extra)
    os.replace(tmp,sp)
    atomic_json(marker,record(n_valid,sample))
    log('Valid map and deterministic scatter sample complete.')
    return valid,sample,n_valid


def summarize(arrays, units, meta, manifest, pred, iso, ntrain, output):
    """Bounded-memory full-pair metrics and exact 1m cell-frame means."""
    Y = arrays['observed']
    N, B = Y.shape
    unit = np.load(output / 'point_unit.npy', mmap_mode='r')
    scene = np.load(output / 'point_scene.npy', mmap_mode='r')
    run_state=json.loads((output/'run_state.json').read_text(encoding='utf-8'))
    identity=hashlib.sha256(json.dumps([run_state['fingerprint'],'ordered-frame-summary-v1',
        N,B,MIN_TRAIN_VIEWS,RANDOM_SEED,SCATTER_SAMPLE_SIZE,HISTOGRAM_BINS,SUMMARY_CHUNK_ROWS]).encode()).hexdigest()
    cache=CACHE_ROOT/'summary_frames';cache.mkdir(parents=True,exist_ok=True)
    valid,sample,n_valid=summary_inputs(arrays,units,manifest,pred,iso,ntrain,output,identity,cache)
    x0, y0 = meta.get('prepare', {}).get('tile_origin_xy', [float(units['x'].min()), float(units['y'].min())])
    ix = np.floor(units['x'] - x0).astype(np.int64)
    iy = np.floor(units['y'] - y0).astype(np.int64)
    xy_unique, uc = np.unique(np.column_stack([ix,iy]), axis=0, return_inverse=True)
    C = len(xy_unique)
    scenes = manifest['scales']['s0.01']['scenes']
    K = len(scenes)
    wls = manifest['wavelengths_nm']
    names = manifest.get('band_names', [f'R{w:g}' for w in wls])
    names = list(names) + ['NDVI']
    jr, jn = int(np.argmin(np.abs(np.asarray(wls)-670))), int(np.argmin(np.abs(np.asarray(wls)-850)))
    def responses(a):
        a = np.asarray(a, np.float64)
        return np.column_stack([a, MET.ndvi(a, jr, jn)])
    bounds = np.searchsorted(scene, np.arange(K+1))
    point_stats = np.zeros((K,B+1,11))
    raster_stats = np.zeros_like(point_stats)
    strata_names = ['train_3_5','train_6_10','train_11_20','train_21_plus',
                    'illumination_shaded','illumination_mixed','illumination_sunlit']
    strata_stats = np.zeros((7,B+1,11))
    valid_units = np.zeros(len(units['n_points']), bool)
    minima, maxima = np.full(B+1,np.inf), np.full(B+1,-np.inf)
    rparts, raster_scene, raster_count, raster_cell = [[],[],[]], [], [], []
    CHUNK = SUMMARY_CHUNK_ROWS
    def frame_metrics(k):
        path=cache/f'frame_{k:03d}.npz'
        if path.exists():
            try:
                with np.load(path) as z:
                    if str(z['identity'])==identity and int(z['frame'])==k:
                        return path
            except (OSError,ValueError,KeyError,zipfile.BadZipFile):
                pass
        sums = [np.zeros((C,B),np.float64) for _ in range(3)]
        count = np.zeros(C,np.int64)
        point=np.zeros((B+1,11));seen=np.zeros(len(valid_units),bool)
        lower,upper=np.full(B+1,np.inf),np.full(B+1,-np.inf)
        chunk_strata=[]
        for a in range(int(bounds[k]), int(bounds[k+1]), CHUNK):
            indices = np.arange(a,min(int(bounds[k+1]),a+CHUNK))
            indices = indices[valid[indices]]
            if not len(indices):
                continue
            seen[unit[indices]] = True
            raw = [np.asarray(arr[indices],np.float64) for arr in (Y,pred,iso)]
            yy,pp,ii = [responses(v) for v in raw]
            point += sufficient_metrics(yy,pp,ii)
            lower = np.minimum(lower,np.nanmin(np.minimum(yy,pp),axis=0))
            upper = np.maximum(upper,np.nanmax(np.maximum(yy,pp),axis=0))
            nt = ntrain[indices]
            sun = units['sun_visibility'][unit[indices]]
            masks = [(nt>=3)&(nt<=5),(nt>=6)&(nt<=10),(nt>=11)&(nt<=20),nt>=21,
                     sun<.1,(sun>=.1)&(sun<.7),sun>=.7]
            per_chunk=np.zeros_like(strata_stats)
            for j,mask in enumerate(masks):
                if mask.any():
                    per_chunk[j] = sufficient_metrics(yy[mask],pp[mask],ii[mask])
            chunk_strata.append(per_chunk)
            cell = uc[unit[indices]]
            count += np.bincount(cell,minlength=C)
            for dest,src in zip(sums,raw):
                for b in range(B):
                    dest[:,b] += np.bincount(cell,weights=src[:,b],minlength=C)
        keep = count>0
        means = [s[keep]/count[keep,None] for s in sums]
        raster=sufficient_metrics(*[responses(v) for v in means])
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as file:
            np.savez(file,identity=identity,frame=k,point=point,raster=raster,
                     observed=means[0],predicted=means[1],isotropic=means[2],
                     count=count[keep].astype(np.int32),cell=np.flatnonzero(keep),
                     minima=lower,maxima=upper,units=np.flatnonzero(seen),
                     chunk_strata=np.asarray(chunk_strata).reshape(-1,7,B+1,11))
        os.replace(tmp,path)
        log(f'Checkpoint full-spectrum point/1m metrics: frame {k+1}/{K}')
        return path
    # Six bounded independent frame workers; root aggregation is strictly in
    # original frame/chunk order, including all seven stratum additions.
    with threadpool_limits(limits=1):
        for k,path in enumerate(ordered_prefetch(frame_metrics,range(K),
                               SUMMARY_WORKERS,SUMMARY_WORKERS)):
            with np.load(path) as z:
                point_stats[k]=z['point'];raster_stats[k]=z['raster']
                minima=np.minimum(minima,z['minima']);maxima=np.maximum(maxima,z['maxima'])
                valid_units[z['units']]=True
                for per_chunk in z['chunk_strata']:
                    for j in range(7):
                        strata_stats[j] += per_chunk[j]
                for dest,name in zip(rparts,('observed','predicted','isotropic')):
                    dest.append(z[name])
                n=len(z['count'])
                raster_scene.append(np.full(n,k,np.int16))
                raster_count.append(z['count']);raster_cell.append(z['cell'])
            log(f'Complete full-spectrum point/1m metrics: frame {k+1}/{K}')
    raster_y,raster_p,raster_i = [np.concatenate(parts) for parts in rparts]
    raster_scene = np.concatenate(raster_scene)
    raster_count = np.concatenate(raster_count)
    raster_cell = np.concatenate(raster_cell)
    rows,scene_rows,strata_rows = [],[],[]
    for scale,stats in [('point',point_stats),('1m',raster_stats)]:
        for b,name in enumerate(names):
            row_identity = {'scale':scale,'band':name,'wavelength_nm':wls[b] if b<B else ''}
            rows.append({**row_identity,**finish_metrics(stats[:,b].sum(0))})
            for k,sc in enumerate(scenes):
                scene_rows.append({**row_identity,'scene_id':sc['scene_id'],**finish_metrics(stats[k,b])})
    for j,label in enumerate(strata_names):
        for b,name in enumerate(names):
            strata_rows.append({'scale':'point','stratum':label,'band':name,
                                'wavelength_nm':wls[b] if b<B else '',**finish_metrics(strata_stats[j,b])})
    np.savez_compressed(output / 'raster_1m_pairs.npz', observed=raster_y,predicted=raster_p,
                        scene=raster_scene,points_per_pair=raster_count,
                        cell_ix=xy_unique[raster_cell,0],cell_iy=xy_unique[raster_cell,1],
                        origin_xy=[x0,y0],cell_size_m=1.0,wavelengths_nm=wls)
    write_csv(output / 'per_band_metrics.csv',rows)
    write_csv(output / 'per_scene_metrics.csv',scene_rows)
    write_csv(output / 'per_stratum_metrics.csv',strata_rows)
    # Histograms retain complete counts for the manuscript candidate bands.
    # The full164 spectra remain in the unbiased point sample and full predictions.
    selected = list(dict.fromkeys(int(np.argmin(np.abs(np.asarray(wls)-v)))
                                  for v in [450,550,650,786,850,1002]))+[B]
    histograms = {}
    edges = {}
    for b in selected:
        lo,hi = minima[b],maxima[b]
        if not np.isfinite(lo+hi):
            lo,hi=-1.,1.
        if hi<=lo:
            hi=lo+1e-6
        edges[b]=np.linspace(lo,hi,HISTOGRAM_BINS+1)
        histograms[f'band_{b:03d}_point_counts']=np.zeros((HISTOGRAM_BINS,HISTOGRAM_BINS),np.int64)
        histograms[f'band_{b:03d}_point_edges']=edges[b]
    needed=list(dict.fromkeys([b for b in selected if b<B]+[jr,jn]))
    hist_identity=hashlib.sha256((identity+repr(selected)).encode()+
                                np.concatenate([edges[b] for b in selected]).tobytes()).hexdigest()
    def frame_histogram(k):
        path=cache/f'histogram_{k:03d}.npz'
        if path.exists():
            try:
                with np.load(path) as z:
                    if str(z['identity'])==hist_identity:
                        return path
            except (OSError,ValueError,KeyError,zipfile.BadZipFile):
                pass
        counts=np.zeros((len(selected),HISTOGRAM_BINS,HISTOGRAM_BINS),np.int64)
        for a in range(int(bounds[k]),int(bounds[k+1]),100_000):
            indices=np.arange(a,min(int(bounds[k+1]),a+100_000))
            indices=indices[valid[indices]]
            if not len(indices):
                continue
            yy,pp=[np.column_stack([arr[indices,b] for b in needed]) for arr in (Y,pred)]
            for j,b in enumerate(selected):
                if b==B:
                    dy,dp=[MET.ndvi(v,needed.index(jr),needed.index(jn)) for v in (yy,pp)]
                else:
                    dy,dp=yy[:,needed.index(b)],pp[:,needed.index(b)]
                finite=np.isfinite(dy)&np.isfinite(dp)
                counts[j] += np.histogram2d(dy[finite],dp[finite],bins=(edges[b],edges[b]))[0].astype(np.int64)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as file:np.savez(file,identity=hist_identity,counts=counts)
        os.replace(tmp,path)
        log(f'Checkpoint full-spectrum density counts: frame {k+1}/{K}')
        return path
    with threadpool_limits(limits=1):
        for path in ordered_prefetch(frame_histogram,range(K),SUMMARY_WORKERS,SUMMARY_WORKERS):
            with np.load(path) as z:counts=z['counts']
            for j,b in enumerate(selected):
                histograms[f'band_{b:03d}_point_counts'] += counts[j]
    for b in selected:
        if b==B:
            dy,dp=[MET.ndvi(v,jr,jn) for v in (raster_y,raster_p)]
        else:
            dy,dp=raster_y[:,b],raster_p[:,b]
        finite=np.isfinite(dy)&np.isfinite(dp)
        lo,hi=min(dy[finite].min(),dp[finite].min()),max(dy[finite].max(),dp[finite].max())
        e=np.linspace(lo,hi if hi>lo else lo+1e-6,HISTOGRAM_BINS+1)
        histograms[f'band_{b:03d}_1m_counts']=np.histogram2d(dy[finite],dp[finite],bins=(e,e))[0].astype(np.int64)
        histograms[f'band_{b:03d}_1m_edges']=e
    np.savez_compressed(output / 'density_counts.npz',**histograms)
    return {'n_point_pairs':int(n_valid),'n_1m_pairs':int(len(raster_scene)),
            'n_point_units':int(valid_units.sum()),
            'ndvi_red_nm':wls[jr],'ndvi_nir_nm':wls[jn],
            'sample_size':int(len(sample)),'sample_seed':RANDOM_SEED,
            'histogram_band_indices':selected,'histogram_ndvi_index':B,
            'sample_method':'uniform without replacement over all valid point-frame pairs; no jitter/smoothing',
            'histogram_method':'complete valid-pair counts for candidate bands; full joint observed/predicted range; no clipping/smoothing'}


def verify_small(data, spec, tolerance=2e-6):
    """Compare optimized global+local path to the original on complete histories."""
    M.interp_residuals = ORIGINAL_INTERP_RESIDUALS
    M.apply_local = ORIGINAL_APPLY_LOCAL
    original = M.lovo_predict(data, spec, min_train=MIN_TRAIN_VIEWS)
    M.interp_residuals = joint_band_kriging
    M.apply_local = BACKEND_APPLY_LOCAL
    X = M.design(data.cols, spec, data.units, data.meta['_sza'], data.meta['_saa']).astype(np.float32)
    V = np.column_stack([data[c] for c in ('vx', 'vy', 'vz')]).astype(np.float32)
    R = M.dense_index(data)
    Y, xx, ww, vv, has = unit_history(R, data['y'], X, data['w'], V)
    G, h = global_contribution(Y, xx, ww)
    beta = np.stack([M._solve(G[k], h[k], spec['ridge_rel']) for k in range(len(data.scenes))])
    p, i, nt = predict_history(Y, xx, ww, vv, has, beta, spec)
    test = np.full_like(original['pred'], np.nan)
    test_iso = np.full_like(test, np.nan)
    test[R[has]], test_iso[R[has]] = p[has], i[has]
    if not np.allclose(test, original['pred'], rtol=tolerance, atol=2e-8, equal_nan=True):
        raise AssertionError(f'Prediction equivalence failed; max delta={np.nanmax(np.abs(test-original["pred"]))}')
    if not np.allclose(test_iso, original['iso'], rtol=tolerance, atol=2e-8, equal_nan=True):
        raise AssertionError('Isotropic baseline equivalence failed.')
    beta_ref = np.stack([original['beta'][(k, None)][:, 0, :] for k in range(len(data.scenes))])
    return {'n_real_points': int(R.shape[0]), 'n_observations': int(data.n), 'n_bands': int(data['y'].shape[1]),
            'max_abs_prediction_difference': float(np.nanmax(np.abs(test-original['pred']))),
            'max_abs_global_beta_difference': float(np.max(np.abs(beta-beta_ref))),
            'rtol': tolerance, 'atol': 2e-8}


def verification_from_prepared(arrays, units, meta, manifest, spec):
    R = arrays['rows']
    available = np.flatnonzero((R >= 0).sum(1) >= 5)
    rng = np.random.default_rng(RANDOM_SEED)
    uid = np.sort(rng.choice(available, min(96, available.size), replace=False))
    obs = np.sort(R[uid][R[uid] >= 0])
    d = ObsData()
    scene = np.load(OUTPUT / 'point_scene.npy', mmap_mode='r')[obs]
    unit = np.load(OUTPUT / 'point_unit.npy', mmap_mode='r')[obs]
    d.cols = {'k': scene, 'unit': np.searchsorted(uid, unit).astype(np.int32),
              'y': np.asarray(arrays['observed'][obs]), 'w': np.asarray(arrays['W'][obs])}
    for c, j in [('vx', 0), ('vy', 1), ('vz', 2)]:
        d.cols[c] = arrays['V'][obs, j]
    # Reconstruct exact design through temporary term_values override confined to verification.
    d.units = {k: (v[uid] if np.ndim(v) and len(v) == len(units['n_points']) else v) for k, v in units.items()}
    d.scenes = [s['scene_id'] for s in manifest['scales']['s0.01']['scenes']]
    d.meta = dict(meta, _sza=np.zeros(len(d.scenes)), _saa=np.zeros(len(d.scenes)))
    original_design = M.design
    M.design = lambda cols, *_args: np.asarray(arrays['X'][obs])
    try:
        return verify_small(d, spec)
    finally:
        M.design = original_design


def main():
    start = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = CACHE_ROOT
    cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(INPUT_MANIFEST.read_text(encoding='utf-8'))
    if 's0.01' not in manifest.get('scales', {}):
        raise RuntimeError('Full-point observation export has not completed; s0.01 is missing.')
    if not manifest.get('complete', True):
        raise RuntimeError('Observation manifest is partial; wait for the full-point export.')
    if float(manifest['scales']['s0.01'].get('point_tile_fraction', 0)) != 1.0:
        raise RuntimeError('This run requires the full cloud: point_tile_fraction must be 1.0.')
    spec = M.get_spec(MODEL_NAME) if MODEL_NAME in M.MODEL_SPECS else HISTORY.get_spec(MODEL_NAME)
    check_spec(spec)
    backend = configure_backend()
    identity = fingerprint(manifest)
    state_path = OUTPUT / 'run_state.json'
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding='utf-8'))
        if old['fingerprint'] != identity:
            raise RuntimeError('Input/model/settings changed. Choose a new output folder; existing data were preserved.')
        if old.get('status') == 'complete':
            log('This exact input/model run is already complete.')
            return
    state = {'fingerprint': identity, 'status': 'running', 'model': spec,
             'input_manifest': str(INPUT_MANIFEST), 'workers': WORKERS,
             'full_frame_withholding': True, 'all_bands_joint_local_robustness': True,
             'point_scope': 'all point units in the full-cloud s0.01 geometry; no spatial subsampling',
             'keep_cache': KEEP_CACHE, 'defer_cache_cleanup': DEFER_CACHE_CLEANUP,
             'local_backend': backend, 'wavelengths_nm': manifest['wavelengths_nm'],
             'note': 'Full-spectrum GLU weights can differ from the old seven-band model because its training residual robustness pools all physical bands.'}
    atomic_json(state_path, state)
    arrays, units, meta, counts = prepare(manifest, cache, OUTPUT, spec)
    if VERIFY_BEFORE_RUN and not (OUTPUT / 'estimator_equivalence.json').exists():
        report = verification_from_prepared(arrays, units, meta, manifest, spec)
        atomic_json(OUTPUT / 'estimator_equivalence.json', report)
        log(f'Original estimator equivalence passed: {report}')
    beta = np.load(cache / 'beta.npy') if (cache / 'beta.npy').exists() else fit_global(arrays, cache, spec)
    np.save(OUTPUT / 'global_coefficients.npy', beta)
    pred, iso, ntrain = run_predictions(arrays, beta, cache, OUTPUT, spec)
    summary = summarize(arrays, units, meta, manifest, pred, iso, ntrain, OUTPUT)
    state.update(status='complete', elapsed_seconds=time.time()-start, **counts, **summary)
    atomic_json(state_path, state)
    del arrays, pred, iso, ntrain
    gc.collect()
    if not KEEP_CACHE and not DEFER_CACHE_CLEANUP:
        # Only this run's explicitly owned cache directory is removed.
        resolved = cache.resolve()
        if resolved != CACHE_ROOT.resolve():
            raise RuntimeError('Refusing an unexpected cache path.')
        shutil.rmtree(resolved)
    log(f'Complete: {OUTPUT}')


if __name__ == '__main__':
    main()
