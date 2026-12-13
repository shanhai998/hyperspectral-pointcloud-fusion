# -*- coding: utf-8 -*-
"""Prepare native hpf_v1 observations for every deduplicated LiDAR point.

Run this file directly. Parameters are embedded below. Existing registration,
scene QA, and scale-independent full-cloud illumination are reused unchanged.
Each deduplicated point is one unit; no tile or unit subsampling is allowed.
Native 03_build_observations.py generates all scene observations and the same
seven reference bands, retained for auditing later 164-band extraction.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths

import copy, hashlib, importlib.util, json, os, shutil, time

sys.dont_write_bytecode = True
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '1'

# -------------------------- Embedded parameters -----------------------------
PROJECT_ROOT = hpf_paths.CODE_ROOT
POINT_CONFIG = hpf_paths.location("HPF_POINT_CONFIG", PROJECT_ROOT / "config/hpf_v1_point.yaml")
SOURCE_ROOT = (hpf_paths.RESULTS_ROOT / 'fusion/1ha')
OUTPUT_ROOT = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha')
GEOMETRY_ROOT = OUTPUT_ROOT / 'geometry'
POINT_GEOMETRY_DIR = GEOMETRY_ROOT / '03_observations' / 's0.01'
GEOMETRY_WORKERS = 8
KEEP_CACHE = False
REFERENCE_WAVELENGTHS = [450, 550, 650, 670, 786, 850, 1002]
# ---------------------------------------------------------------------------

import numpy as np
NATIVE_PATH = PROJECT_ROOT / 'fusion' / 'scripts' / '03_build_observations.py'
_spec = importlib.util.spec_from_file_location('hpf_native_allpoint_geometry', NATIVE_PATH)
NATIVE = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = NATIVE
_spec.loader.exec_module(NATIVE)
_NATIVE_WORKER_INIT = NATIVE._worker_init


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def fingerprint(path: Path, content: bool = False) -> dict:
    st = path.stat()
    result = {'path': str(path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    if content:
        result['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def configuration() -> dict:
    cfg = NATIVE.load_config(POINT_CONFIG)
    cfg['fusion'].update(workers=GEOMETRY_WORKERS, support_m=.01, scales_m=[.01],
                         point_tile_fraction=1., cache_tag='all_points')
    cfg['bands'].update(mode='subset', wavelengths_nm=REFERENCE_WAVELENGTHS,
                        average_halfwidth_bands=0)
    cfg['dirs'].update(root=str(GEOMETRY_ROOT), scenes=str(SOURCE_ROOT / '01_scenes'),
                       registration=str(SOURCE_ROOT / '02_registration'),
                       observations_root=str(GEOMETRY_ROOT / '03_observations'),
                       observations=str(POINT_GEOMETRY_DIR),
                       cache=str(GEOMETRY_ROOT / 'cache'), logs=str(GEOMETRY_ROOT / 'logs'))
    cfg['project']['output_root'] = str(GEOMETRY_ROOT)
    cfg['project']['keep_cache'] = KEEP_CACHE
    return cfg


def source_check(cfg: dict, oc: dict, cams: dict) -> tuple[dict, dict]:
    src_cache = SOURCE_ROOT / '_cache' / 'observations_point'
    sig = NATIVE.load_json(src_cache / 'prepare_signature.json')
    info = NATIVE.load_json(src_cache / 'prepare_info.json')
    pc = Path(cfg['paths']['pointcloud'])
    expected = {
        'pointcloud': str(pc), 'size': pc.stat().st_size, 'mtime': pc.stat().st_mtime,
        'scales_m': [.01], 'support_m': .01, 'dedup_mm': float(oc['dedup_mm']),
        'exclude_classes': list(oc['exclude_classes']), 'illumination': oc['illumination'],
        'tile_m': float(oc['tile_m']), 'normal_k': int(oc['normal_k']),
        'normal_conf': 'planarity', 'surface_normals': 'v1', 'origin': cams['origin_xyz'],
    }
    for key, value in expected.items():
        if sig.get(key) != value:
            raise ValueError(f'Cannot reuse full-cloud preprocessing: {key} differs.')
    n = int(info['points_used'])
    loc = np.load(src_cache / 'loc.npy', mmap_mode='r')
    if loc.shape != (n, 3):
        raise ValueError('Source cache does not contain all deduplicated points.')
    with np.load(SOURCE_ROOT / '03_observations' / 's0.01' / 'points.npz') as z:
        if z['xyz'].shape != (n, 3) or z['unit'].shape != (n,):
            raise ValueError('Source points.npz does not contain the full cloud.')
    target_sig = {**expected, 'point_tiles': [1., int(oc['point_seed'])]}
    return target_sig, info


def prepare_all_points(cfg: dict, oc: dict, cams: dict, sj: dict,
                       scales: list, cache_dir: Path) -> dict:
    """Native point-unit preparation with exact reuse of full-cloud inputs."""
    if scales != [.01] or float(oc['point_tile_fraction']) != 1.:
        raise ValueError('This run requires every point, exclusively at point support.')
    sig, source_info = source_check(cfg, oc, cams)
    od = POINT_GEOMETRY_DIR
    needed = [od / 'units.npz', od / 'points.npz', cache_dir / 'loc.npy',
              cache_dir / 'svf.npy', cache_dir / 'sunvis.npy', cache_dir / 'unit_s0.01.npy']
    sig_path = cache_dir / 'prepare_signature.json'
    if sig_path.exists() and NATIVE.load_json(sig_path) == sig and all(p.exists() for p in needed):
        info = NATIVE.load_json(cache_dir / 'prepare_info.json')
        info['_recomputed'] = False
        NATIVE.log(f'Resume geometry: all {info["points_used"]:,} points; no subsampling.')
        return info

    t0 = time.time()
    src_cache = SOURCE_ROOT / '_cache' / 'observations_point'
    source_od = SOURCE_ROOT / '03_observations' / 's0.01'
    od.mkdir(parents=True, exist_ok=True)
    loc = np.load(src_cache / 'loc.npy')
    n = loc.shape[0]
    unit = np.arange(n, dtype=np.int32)
    with np.load(source_od / 'points.npz') as z:
        points = {k: z[k] for k in z.files}
    # points.npz already stores the entire deduplicated cloud, including points
    # outside the old 25% evaluation tiles. Only its unit mapping changes here.
    if not np.array_equal((points['xyz']-np.asarray(cams['origin_xyz'])).astype(np.float32), loc):
        raise ValueError('Cached coordinates and full point table are inconsistent.')
    points['unit'] = unit
    for name in ['loc.npy', 'svf.npy', 'sunvis.npy']:
        shutil.copy2(src_cache / name, cache_dir / name)
    np.save(cache_dir / 'unit_s0.01.npy', unit)
    NATIVE.log(f'Reused full-cloud illumination for {n:,} points; computing native point normals.')
    kq = NATIVE.normal_k_for_scale(oc, .01)
    normal, confidence = NATIVE.unit_normals(loc, loc, kq)
    ic = oc['illumination']
    top, ground = NATIVE.ill.surface_normals_grid(loc, float(ic['top_grid_m']), float(ic['ground_grid_m']))
    def normalize(a):
        a = np.asarray(a, dtype=np.float64)
        return (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    top, ground = normalize(top), normalize(ground)
    tile = float(oc['tile_m'])
    tx = np.floor((loc[:, 0]-loc[:, 0].min())/tile).astype(np.int32)
    ty = np.floor((loc[:, 1]-loc[:, 1].min())/tile).astype(np.int32)
    tile_id = tx*1000+ty
    tiles = np.unique(tile_id)
    units = {'n_points': np.ones(n, np.int32), 'x': loc[:, 0], 'y': loc[:, 1], 'z': loc[:, 2],
             'sun_visibility': points['sun_visibility'].astype(np.float32),
             'sky_view_factor': points['sky_view_factor'].astype(np.float32),
             'depth_below_canopy_m': points['depth_below_canopy_m'].astype(np.float32),
             'height_above_ground_m': points['height_above_ground_m'].astype(np.float32),
             'edge_distance_m': NATIVE.ill.edge_distance(loc).astype(np.float32), 'tile_id': tile_id,
             'nx': normal[:, 0], 'ny': normal[:, 1], 'nz': normal[:, 2], 'normal_conf': confidence,
             'top_nx': top[:, 0], 'top_ny': top[:, 1], 'top_nz': top[:, 2],
             'gnd_nx': ground[:, 0], 'gnd_ny': ground[:, 1], 'gnd_nz': ground[:, 2],
             'intensity': points.get('src_intensity', np.full(n, np.nan, np.float32)).astype(np.float32)}
    # Every old sampled point must reproduce its original unit geometry exactly.
    old_map = np.load(src_cache / 'unit_s0.01.npy')
    old_idx = np.flatnonzero(old_map >= 0)
    errors = {}
    with np.load(source_od / 'units.npz') as old:
        for name, value in units.items():
            a, b = value[old_idx], old[name][old_map[old_idx]]
            if not np.allclose(a, b, rtol=0, atol=1e-7, equal_nan=True):
                raise ValueError(f'Native geometry replication failed: {name}; max={np.nanmax(np.abs(a-b))}')
            errors[name] = float(np.nanmax(np.abs(a.astype(float)-b.astype(float))))
    np.savez(od / 'units.npz', **units)
    np.savez(od / 'points.npz', **points)
    info = copy.deepcopy(source_info)
    scale_info = {'support_m': .01, 'units': n, 'mean_points_per_unit': 1., 'normal_k': kq,
                  'normal_conf_median': float(np.median(confidence)), 'tiles': len(tiles), 'point_level': True,
                  'tile_origin_xy': [float(loc[:, 0].min()), float(loc[:, 1].min())], 'tile_m': tile,
                  'point_tiles_selected': tiles.astype(int).tolist(), 'point_tile_fraction': 1.}
    info.update(scales={'0.01': scale_info}, support_m=.01, units=n, mean_points_per_unit=1.,
                seconds=time.time()-t0, full_point_geometry=True,
                reused_full_cloud_preprocessing=str(src_cache), original_sample_replication_max_abs=errors)
    NATIVE.save_json(info, cache_dir / 'prepare_info.json')
    NATIVE.save_json(sig, sig_path)
    atomic_json(GEOMETRY_ROOT / 'geometry_manifest.json', {
        'status': 'observations_running', 'points_used': n, 'units': n, 'point_tile_fraction': 1.,
        'point_geometry_dir': str(od), 'reference_bands_nm': REFERENCE_WAVELENGTHS,
        'native_geometry_equivalence': errors})
    info['_recomputed'] = True
    NATIVE.log(f'Prepared all {n:,} point units in {len(tiles)} tiles; original sampled geometry reproduced.')
    return info


def worker_init(cache_dir: str, oc: dict, scales: list) -> None:
    import cv2
    cv2.setNumThreads(1)
    _NATIVE_WORKER_INIT(cache_dir, oc, scales)


def smoke_check(output_path: Path) -> dict:
    """Bounded read-only check against 128 native sampled-point normals."""
    cfg = configuration()
    oc = NATIVE.deep_merge(NATIVE.DEFAULT_OBS_CFG, cfg['fusion'])
    cams = NATIVE.load_json(SOURCE_ROOT / '02_registration' / 'cameras.json')
    sig, info = source_check(cfg, oc, cams)
    src_cache = SOURCE_ROOT / '_cache' / 'observations_point'
    loc = np.load(src_cache / 'loc.npy')
    old_map = np.load(src_cache / 'unit_s0.01.npy')
    indices = np.flatnonzero(old_map >= 0)
    selected = indices[np.linspace(0, len(indices)-1, 128).astype(int)]
    normal, conf = NATIVE.unit_normals(loc, loc[selected], 24)
    with np.load(SOURCE_ROOT / '03_observations' / 's0.01' / 'units.npz') as old:
        source_n = np.column_stack([old[k][old_map[selected]] for k in ['nx','ny','nz']])
        source_c = old['normal_conf'][old_map[selected]]
    np.testing.assert_allclose(normal, source_n, rtol=0, atol=1e-7)
    np.testing.assert_allclose(conf, source_c, rtol=0, atol=1e-7)
    mask, tiles = NATIVE.point_tile_selection(loc, float(oc['tile_m']), 1., int(oc['point_seed']))
    assert np.all(mask) and mask.sum() == info['points_used']
    result = {'status': 'passed', 'points_used': int(info['points_used']), 'tiles': len(tiles),
              'point_tile_fraction': 1., 'normal_check_points': 128,
              'normal_max_abs_error': float(np.max(np.abs(normal-source_n))),
              'confidence_max_abs_error': float(np.max(np.abs(conf-source_c))),
              'source_signature_verified': sig, 'new_geometry_dir': str(POINT_GEOMETRY_DIR)}
    atomic_json(output_path, result)
    return result


def main() -> None:
    cfg = configuration()
    expected_root = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha').resolve()
    if not GEOMETRY_ROOT.resolve().is_relative_to(expected_root):
        raise ValueError('Geometry output must remain inside the new full-spectrum run.')
    GEOMETRY_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(GEOMETRY_ROOT / 'geometry_config.json', cfg)
    qa_source = SOURCE_ROOT / '03_observations' / 'scene_qa.json'
    qa_target = GEOMETRY_ROOT / '03_observations' / 'scene_qa.json'
    qa_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(qa_source, qa_target)
    sources = [NATIVE_PATH, POINT_CONFIG, qa_source,
               SOURCE_ROOT / '01_scenes' / 'scenes.json', SOURCE_ROOT / '02_registration' / 'cameras.json',
               SOURCE_ROOT / '_cache' / 'observations_point' / 'prepare_signature.json']
    atomic_json(GEOMETRY_ROOT / 'geometry_manifest.json', {
        'status': 'preparing', 'point_tile_fraction': 1., 'point_geometry_dir': str(POINT_GEOMETRY_DIR),
        'workers': GEOMETRY_WORKERS, 'sources': [fingerprint(p, True) for p in sources]})
    NATIVE.prepare = prepare_all_points
    NATIVE._worker_init = worker_init
    NATIVE.load_config = lambda _: cfg
    sys.argv = [str(Path(__file__)), '--config', str(POINT_CONFIG)]
    NATIVE.main()
    meta = NATIVE.load_json(POINT_GEOMETRY_DIR / 'observations_meta.json')
    if meta['prepare']['units'] != meta['prepare']['points_used'] or meta['prepare']['point_tile_fraction'] != 1.:
        raise ValueError('Final geometry metadata does not cover every deduplicated point.')
    atomic_json(GEOMETRY_ROOT / 'geometry_manifest.json', {
        'status': 'complete', 'point_geometry_dir': str(POINT_GEOMETRY_DIR),
        'points_used': meta['prepare']['points_used'], 'units': meta['prepare']['units'],
        'point_tile_fraction': 1., 'scenes_prepared': meta['scenes'],
        'qa_excluded': NATIVE.load_json(qa_target)['excluded'], 'reference_bands_nm': REFERENCE_WAVELENGTHS,
        'native_geometry_equivalence': meta['prepare']['original_sample_replication_max_abs'],
        'workers': GEOMETRY_WORKERS, 'keep_cache': KEEP_CACHE,
        'sources': [fingerprint(p, True) for p in sources]})
    # The small native cache enables deterministic resume and is intentionally
    # retained until the parent pipeline has completed fusion and LOVO. The
    # parent runner honours KEEP_CACHE when cleaning only this run's own cache.


if __name__ == '__main__':
    main()
