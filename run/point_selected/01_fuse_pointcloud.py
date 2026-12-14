# -*- coding: utf-8 -*-
"""Export independent point-level, selected-band fusion from saved observations.

No registration, spectral resampling, reconstruction, or validation is rerun.
Set RUN_FULL_EXPORT=False to run only the bounded self-test. Its report and
the optional full export are written under the configured point_fusion directory.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths

import os
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import csv
import hashlib
import json
import shutil
import struct
sys.dont_write_bytecode = True
import time
import zipfile
from contextlib import contextmanager
import numpy as np

# --------------------------- Embedded parameters ---------------------------
PROJECT_ROOT = hpf_paths.CODE_ROOT
SOURCE_MANIFEST = (hpf_paths.RESULTS_ROOT / 'full_spectrum/1ha/observations/manifest.json')
OUTPUT_ROOT = (hpf_paths.RESULTS_ROOT / 'point_fusion/1ha')
CACHE_ROOT = (hpf_paths.CACHE_ROOT / 'hpf_point_fusion')
TEST_OUTPUT = OUTPUT_ROOT
PRODUCT_NAME = 'hpf_1ha_point_selected_bands.laz'
SELECTED_WAVELENGTHS = [450., 550., 650., 670., 786., 850., 1002.]
N_BANDS = len(SELECTED_WAVELENGTHS)
FUSION_SCALE = 's0.01'  # Point-mode identifier, NOT a 1 cm spectral resolution.
MIN_P_SELF, MIN_F_VALID = 0.5, 0.9
POINTS_PER_BLOCK = 100_000
WRITE_ROWS = 50_000
KEEP_CACHE = False
RUN_FULL_EXPORT = True
SELF_TEST_POINTS = 128
MAX_RSS_BYTES = 2 * 1024**3
# ---------------------------------------------------------------------------

QUALITY_DTYPES = {'n_views': 'i2', 'n_clear_views': 'i2',
                  'fused_from_clear': 'u1', 'view_cv': 'f4',
                  'mean_view_zenith_deg': 'f4'}

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def load_selected_manifest():
    """Retain the existing full-cloud scene list; use native seven-band values."""
    manifest = read_json(SOURCE_MANIFEST)
    scale = manifest['scales'][FUSION_SCALE]
    meta = read_json(scale['metadata_path'])
    if meta['wavelengths_nm'] != SELECTED_WAVELENGTHS:
        raise ValueError('Native geometry band order differs from the requested seven bands.')
    if meta['band_names'] != ['R450', 'R550', 'R650', 'R670', 'R786', 'R850', 'R1002']:
        raise ValueError('Unexpected native physical band names.')
    original_wavelengths = manifest['wavelengths_nm']
    manifest['bands_0based'] = [original_wavelengths.index(w) for w in SELECTED_WAVELENGTHS]
    manifest['wavelengths_nm'] = list(meta['wavelengths_nm'])
    manifest['band_names'] = list(meta['band_names'])
    manifest['input_value_source'] = 'geometry_npz:vals (existing native seven-band observations)'
    for e in scale['scenes']:
        e['shape'] = [e['shape'][0], N_BANDS]
    return manifest

def atomic_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    tmp.replace(p)

def sync(path):
    with Path(path).open('r+b') as f:
        os.fsync(f.fileno())

def close_map(a):
    if isinstance(a, np.memmap):
        a._mmap.close()

def rss_guard():
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except ImportError:
        if os.name != 'nt': return None
        import ctypes
        from ctypes import wintypes
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCounters(); counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), 'Cannot inspect the current process working set.')
        rss = counters.WorkingSetSize
    if rss > MAX_RSS_BYTES:
        raise MemoryError(f'Working set {rss / 1024**3:.2f} GiB exceeds the configured 2 GiB bound. '
                          'Checkpoint retained; inspect memory use before changing the configuration.')
    return rss

def fingerprint(manifest):
    scale = manifest['scales'][FUSION_SCALE]
    paths = [SOURCE_MANIFEST, Path(scale['units_npz']), Path(scale['points_npz']),
             Path(scale['metadata_path'])]
    for e in scale['scenes']:
        paths.append(Path(e['geometry_npz']))
    sources = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    spec = {'schema': 'hpf-independent-point-fusion-v1', 'scale_key': FUSION_SCALE,
            'min_p_self': MIN_P_SELF, 'min_f_valid': MIN_F_VALID,
            'bands': manifest['bands_0based'], 'excluded_scenes': manifest['excluded_scenes'],
            'sources': sources, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'algorithm': 'ordered-scene weighted sum; clear-first; finite-candidate fallback; per point'}
    # The complete script hash deliberately makes checkpoint reuse conservative;
    # changing any embedded setting requires a compatible new run directory.
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode('utf-8')).hexdigest()
    return digest, spec

def npz_layout(path, member):
    """Inspect the local ZIP header and embedded NPY header without reading data."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member + '.npy')
        if info.flag_bits & 1:
            raise ValueError(f'Encrypted array is unsupported: {path}:{member}')
        if info.compress_type != zipfile.ZIP_STORED:
            return None
        local_offset, uncompressed = info.header_offset, info.file_size
    with path.open('rb') as f:
        f.seek(local_offset)
        header = f.read(30)
        if header[:4] != b'PK\x03\x04':
            raise ValueError(f'Invalid ZIP local header: {path}')
        name_length, extra_length = struct.unpack_from('<HH', header, 26)
        npy_start = local_offset + 30 + name_length + extra_length
        f.seek(npy_start)
        version = np.lib.format.read_magic(f)
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ValueError(f'Unsupported NPY version: {version}')
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        offset = f.tell()
    if dtype.hasobject or not dtype.isnative:
        raise ValueError(f'Only native-endian numeric arrays are accepted: {path}:{member} {dtype}')
    if offset - npy_start + int(np.prod(shape)) * dtype.itemsize != uncompressed:
        raise ValueError(f'Embedded array size mismatch: {path}:{member}')
    return {'shape': shape, 'dtype': dtype, 'order': 'F' if fortran else 'C', 'offset': offset}

def map_array(path, member, fallback_dir=None):
    layout = npz_layout(path, member)
    if layout is not None:
        return np.memmap(path, mode='r', **layout)
    # Only a compressed archive needs extraction. Never extract to a source dir.
    if fallback_dir is None:
        with np.load(path, allow_pickle=False) as z:
            return np.array(z[member], copy=True)
    fallback_dir = Path(fallback_dir)
    fallback_dir.mkdir(parents=True, exist_ok=True)
    token = hashlib.sha256(str(Path(path).resolve()).encode('utf-8')).hexdigest()[:16]
    target = fallback_dir / f'{token}_{member}.npy'
    if not target.exists():
        with np.load(path, allow_pickle=False) as z:
            arr = z[member]
        tmp = target.with_name(target.name + '.partial')
        with tmp.open('wb') as f:
            np.save(f, arr, allow_pickle=False); f.flush(); os.fsync(f.fileno())
        tmp.replace(target)
    return np.load(target, mmap_mode='r', allow_pickle=False)

@contextmanager
def scene_arrays(entry, fallback_dir=None):
    arrays = {}
    try:
        for key in ('unit', 'w', 'p_self', 'f_valid', 'vz'):
            arrays[key] = map_array(entry['geometry_npz'], key, fallback_dir)
        arrays['y'] = map_array(entry['geometry_npz'], 'vals', fallback_dir)
        yield arrays
    finally:
        for a in arrays.values():
            close_map(a)

def validate_sources(manifest):
    if not manifest.get('complete') or manifest.get('pending_scales'):
        raise ValueError('Source observation manifest is incomplete.')
    if manifest.get('schema') != 'hpf-full-spectrum-observations-v1':
        raise ValueError('Unknown source manifest schema.')
    if len(manifest['bands_0based']) != N_BANDS:
        raise ValueError('Expected the seven declared physical bands only.')
    scale = manifest['scales'][FUSION_SCALE]
    if scale['point_tile_fraction'] != 1.0:
        raise ValueError('This export requires the complete point domain.')
    points = map_array(scale['points_npz'], 'unit')
    counts = map_array(scale['units_npz'], 'n_points')
    n = len(points)
    try:
        if len(counts) != n:
            raise ValueError('Point and support-unit counts differ.')
        for start in range(0, n, POINTS_PER_BLOCK):
            stop = min(start + POINTS_PER_BLOCK, n)
            if not np.array_equal(points[start:stop], np.arange(start, stop)):
                raise ValueError('The source is not an identity point-to-unit mapping.')
            if not np.all(counts[start:stop] == 1):
                raise ValueError('A source unit contains more than one point.')
    finally:
        close_map(points); close_map(counts)
    rows = 0
    for e in scale['scenes']:
        with scene_arrays(e) as a:
            if a['y'].shape != tuple(e['shape']) or a['y'].shape[1] != N_BANDS:
                raise ValueError(f'Wrong spectrum shape: {e["scene_id"]}')
            if a['y'].dtype != np.dtype('float32') or not a['y'].dtype.isnative:
                raise ValueError(f'Wrong source spectrum type: {e["scene_id"]}')
            u = a['unit']
            if any(len(a[k]) != len(u) for k in ('w', 'p_self', 'f_valid', 'vz', 'y')):
                raise ValueError(f'Geometry rows differ: {e["scene_id"]}')
            previous = -1
            for start in range(0, len(u), POINTS_PER_BLOCK):
                block = np.array(u[start:start + POINTS_PER_BLOCK], copy=True)
                if block.size and (block[0] <= previous or np.any(np.diff(block) <= 0)):
                    raise ValueError('Scene point IDs must be sorted and unique.')
                if block.size: previous = int(block[-1])
            if len(u) and (int(u[0]) < 0 or int(u[-1]) >= n):
                raise ValueError('A source point ID is outside the point domain.')
            rows += len(u)
        h = map_array(e['geometry_npz'], 'h_px')
        try:
            for start in range(0, len(h), POINTS_PER_BLOCK):
                if not np.all(h[start:start + POINTS_PER_BLOCK] == 0.5):
                    raise ValueError('Expected a one-pixel nominal footprint for every point.')
        finally:
            close_map(h)
    return n, rows

def selected_scene_rows(entry, first, last, ids=None, fallback_dir=None):
    """Copy only the selected rows, then close source mappings to bound RSS."""
    with scene_arrays(entry, fallback_dir) as a:
        if ids is None:
            lo, hi = np.searchsorted(a['unit'], [first, last])
            ix = slice(int(lo), int(hi))
            u = np.array(a['unit'][ix], dtype=np.int64, copy=True) - first
        else:
            pos = np.searchsorted(a['unit'], ids)
            ok = pos < len(a['unit'])
            loc = np.flatnonzero(ok)
            ok[loc] = a['unit'][pos[loc]] == ids[loc]
            u = np.flatnonzero(ok)
            ix = pos[ok]
        y = np.array(a['y'][ix], dtype=np.float64, copy=True)
        w = np.array(a['w'][ix], dtype=np.float64, copy=True)
        clear = (a['p_self'][ix] >= MIN_P_SELF) & (a['f_valid'][ix] >= MIN_F_VALID)
        vz = np.degrees(np.arccos(np.clip(np.array(a['vz'][ix], dtype=np.float64), -1, 1)))
    return u, y, w, clear, vz

def new_sums(n, b):
    return {'s1': np.zeros((n, b)), 's2': np.zeros((n, b)), 'all': np.zeros((n, b)),
            'wc': np.zeros(n), 'wa': np.zeros(n), 'vz': np.zeros(n),
            'na': np.zeros(n, np.int16), 'nc': np.zeros(n, np.int16)}

def accumulate_rows(s, u, y, w, clear_geometry, vz):
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError('Source quality weights must be positive and finite.')
    finite = np.all(np.isfinite(y), axis=1)
    clear = clear_geometry & finite
    s['na'][u] += 1
    uf, yf, wf = u[finite], y[finite], w[finite]
    s['all'][uf] += wf[:, None] * yf
    s['wa'][uf] += wf
    uc, yc, wc = u[clear], y[clear], w[clear]
    s['s1'][uc] += wc[:, None] * yc
    s['s2'][uc] += wc[:, None] * yc * yc
    s['wc'][uc] += wc
    s['vz'][uc] += wc * vz[clear]
    s['nc'][uc] += 1
    return (len(u), int(finite.sum()), int(clear.sum()))

def finish_sums(s):
    has_c, has_a = s['wc'] > 0, s['wa'] > 0
    values = np.full(s['s1'].shape, np.nan)
    values[has_c] = s['s1'][has_c] / s['wc'][has_c, None]
    fallback = has_a & ~has_c
    values[fallback] = s['all'][fallback] / s['wa'][fallback, None]
    view_cv = np.full(len(values), np.nan, np.float32)
    variance = np.maximum(s['s2'][has_c] / s['wc'][has_c, None] - values[has_c] ** 2, 0)
    view_cv[has_c] = np.mean(np.sqrt(variance) / np.maximum(abs(values[has_c]), 1e-6), axis=1)
    mean_vz = np.full(len(values), np.nan, np.float32)
    mean_vz[has_c] = s['vz'][has_c] / s['wc'][has_c]
    return values.astype(np.float32), {'n_views': s['na'], 'n_clear_views': s['nc'],
        'fused_from_clear': has_c.astype(np.uint8), 'view_cv': view_cv,
        'mean_view_zenith_deg': mean_vz}

def real_data_self_test(manifest, n):
    ids = np.unique(np.linspace(0, n - 1, SELF_TEST_POINTS, dtype=np.int64))
    s = new_sums(len(ids), N_BANDS)
    histories = [[] for _ in ids]
    for e in manifest['scales'][FUSION_SCALE]['scenes']:
        u, y, w, clear, vz = selected_scene_rows(e, 0, 0, ids=ids)
        accumulate_rows(s, u, y, w, clear, vz)
        for j, k in enumerate(u):
            histories[int(k)].append((y[j], float(w[j]), bool(clear[j]), float(vz[j])))
    got, q = finish_sums(s)
    expected = np.full(got.shape, np.nan, np.float64)
    expected_nclear = np.zeros(len(ids), dtype=int)
    fallback_count = 0
    for k, history in enumerate(histories):
        finite = [a for a in history if np.all(np.isfinite(a[0]))]
        clear = [a for a in finite if a[2]]
        expected_nclear[k] = len(clear)
        chosen = clear or finite
        if finite and not clear: fallback_count += 1
        if chosen:
            ys = np.stack([a[0] for a in chosen]); ws = np.asarray([a[1] for a in chosen])
            expected[k] = np.average(ys, weights=ws, axis=0)
    np.testing.assert_allclose(got, expected.astype(np.float32), rtol=0, atol=1e-7, equal_nan=True)
    np.testing.assert_array_equal(q['n_clear_views'], expected_nclear)
    np.testing.assert_array_equal(q['n_views'], [len(a) for a in histories])
    # Explicitly cover fallback, no observations, and clear precedence.
    tiny = new_sums(3, 2)
    accumulate_rows(tiny, np.array([0, 1]), np.array([[2., 4.], [3., 9.]]),
                    np.array([1., 2.]), np.array([False, True]), np.array([10., 20.]))
    accumulate_rows(tiny, np.array([1]), np.array([[100., 100.]]),
                    np.array([9.]), np.array([False]), np.array([30.]))
    tiny_values, tiny_q = finish_sums(tiny)
    np.testing.assert_array_equal(tiny_values[:2], [[2., 4.], [3., 9.]])
    assert np.all(np.isnan(tiny_values[2]))
    np.testing.assert_array_equal(tiny_q['fused_from_clear'], [0, 1, 0])
    # A bounded audit confirms that native seven-band values match their saved
    # full-spectrum copies. This does NOT fuse or scan any other spectral band.
    audit_rows = 0
    entries = manifest['scales'][FUSION_SCALE]['scenes']
    for entry in (entries[0], entries[-1]):
        unit = map_array(entry['geometry_npz'], 'unit')
        native = map_array(entry['geometry_npz'], 'vals')
        full = np.load(entry['values_npy'], mmap_mode='r')
        try:
            ix = np.unique(np.linspace(0, len(unit) - 1, 32, dtype=np.int64))
            np.testing.assert_array_equal(native[ix], full[ix][:, manifest['bands_0based']])
            audit_rows += len(ix)
        finally:
            close_map(unit); close_map(native); close_map(full)
    result = {'status': 'passed', 'real_point_ids': ids.tolist(), 'physical_bands': N_BANDS,
              'real_observations': sum(len(a) for a in histories),
              'real_points_with_clear': int(np.count_nonzero(expected_nclear)),
              'real_fallback_points': fallback_count,
              'absolute_tolerance_float32': 1e-7,
              'full_spectrum_copy_audit_rows': audit_rows,
              'input_value_source': manifest['input_value_source'],
              'synthetic_checks': ['finite fallback', 'empty point', 'clear precedence'],
              'full_export_executed': False}
    TEST_OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(TEST_OUTPUT / 'self_test.json', result)
    print(f'Self-test passed: {len(ids)} real point IDs, 7 bands, '
          f'{result["real_observations"]} source observations.', flush=True)
    return result

def open_output_array(path, dtype, shape, create):
    if create:
        return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
    a = np.load(path, mmap_mode='r+')
    if a.shape != shape or a.dtype != np.dtype(dtype):
        raise ValueError(f'Unexpected checkpoint array shape or dtype: {path}')
    return a

def aggregate(manifest, n, signature, cache):
    entries = manifest['scales'][FUSION_SCALE]['scenes']
    checkpoint = cache / 'checkpoint.json'
    partial = OUTPUT_ROOT / 'point_spectra.partial.npy'
    final = OUTPUT_ROOT / 'point_spectra.npy'
    if checkpoint.exists():
        state = read_json(checkpoint)
        if state['fingerprint'] != signature:
            raise ValueError('Resume source fingerprint differs.')
        create = False
    else:
        if partial.exists() or final.exists():
            raise ValueError('Unverified spectra already exist without this run checkpoint.')
        state = {'fingerprint': signature, 'next_point': 0, 'phase': 'aggregating',
                 'scene_counts': [[0, 0, 0] for _ in entries], 'max_rss_bytes': None}
        create = True
    if state['next_point'] == n and final.exists():
        spectral_path = final
    else:
        spectral_path = partial
    fused = open_output_array(spectral_path, 'f4', (n, N_BANDS), create)
    quality = {k: open_output_array(cache / f'{k}.npy', dt, (n,), create)
               for k, dt in QUALITY_DTYPES.items()}
    if create:
        fused.flush()
        for a in quality.values(): a.flush()
        atomic_json(checkpoint, state)
    try:
        for first in range(int(state['next_point']), n, POINTS_PER_BLOCK):
            last = min(first + POINTS_PER_BLOCK, n)
            s = new_sums(last - first, N_BANDS)
            counts = np.zeros((len(entries), 3), dtype=np.int64)
            for j, e in enumerate(entries):
                rows = selected_scene_rows(e, first, last, fallback_dir=cache / 'geometry')
                counts[j] = accumulate_rows(s, *rows)
                del rows
                resident = rss_guard()
                if resident is not None: state['max_rss_bytes'] = max(state['max_rss_bytes'] or 0, resident)
            values, q = finish_sums(s)
            fused[first:last] = values
            for name, a in quality.items(): a[first:last] = q[name]
            del s, values, q
            fused.flush()
            for a in quality.values(): a.flush()
            sync(spectral_path)
            close_map(fused)
            fused = np.load(spectral_path, mmap_mode='r+')
            for name in quality: sync(cache / f'{name}.npy')
            state['scene_counts'] = (np.asarray(state['scene_counts']) + counts).tolist()
            state['next_point'] = last
            atomic_json(checkpoint, state)
            print(f'Point fusion {last:,}/{n:,}', flush=True)
        quality_values = {k: np.array(a, copy=True) for k, a in quality.items()}
    finally:
        close_map(fused)
        for a in quality.values(): close_map(a)
    if spectral_path != final: spectral_path.replace(final)
    qp = OUTPUT_ROOT / 'point_quality.npz'
    with qp.with_name(qp.name + '.partial').open('wb') as f:
        np.savez(f, **quality_values); f.flush(); os.fsync(f.fileno())
    qp.with_name(qp.name + '.partial').replace(qp)
    contributions = []
    for e, c in zip(entries, state['scene_counts']):
        contributions.append({'scene_id': e['scene_id'], 'observations': int(c[0]),
                              'finite_observations': int(c[1]), 'clear_observations': int(c[2])})
    cp = OUTPUT_ROOT / 'scene_contributions.csv'
    with cp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(contributions[0])); writer.writeheader(); writer.writerows(contributions)
    state['phase'] = 'aggregated'
    atomic_json(checkpoint, state)
    return final, quality_values, contributions, state

def write_cloud(manifest, spectra_path, quality):
    """Use the project's LAS mapping, with correct point-support metadata."""
    import laspy
    sys.path.insert(0, str(PROJECT_ROOT / 'fusion'))
    from opf_hsi.pcio import _LAS_STANDARD, _norm_name, _safe_extra_name, check_writer
    scale = manifest['scales'][FUSION_SCALE]
    with np.load(scale['points_npz'], allow_pickle=False) as z:
        points = {k: z[k] for k in z.files}
    xyz = points['xyz']
    fused = np.load(spectra_path, mmap_mode='r')
    n = len(xyz)
    names = manifest['band_names']; wavelengths = np.asarray(manifest['wavelengths_nm'])
    jr, jn = [int(np.argmin(abs(wavelengths - v))) for v in (670., 850.)]
    ndvi = np.full(n, np.nan, np.float32)
    for first in range(0, n, POINTS_PER_BLOCK):
        sl = slice(first, first + POINTS_PER_BLOCK)
        red, nir = np.asarray(fused[sl, jr], float), np.asarray(fused[sl, jn], float)
        with np.errstate(divide='ignore', invalid='ignore'):
            values = (nir - red) / (nir + red)
        values[~np.isfinite(values)] = np.nan
        ndvi[sl] = values
    fields = {k: points[k] for k in ('sun_visibility', 'sky_view_factor', 'illumination_class',
              'depth_below_canopy_m', 'height_above_ground_m')}
    fields['point_id'] = np.arange(n, dtype=np.int32)
    fields.update({k[4:]: v for k, v in points.items() if k.startswith('src_')})
    header = laspy.LasHeader(point_format=7, version='1.4')
    header.scales = np.array([0.001] * 3); header.offsets = np.floor(np.nanmin(xyz, axis=0))
    used = {x.lower() for x in header.point_format.dimension_names}
    defs = [laspy.ExtraBytesParams(name=nm, type=np.float32, description=f'point DRF at {wl:g} nm')
            for nm, wl in zip(names, wavelengths)]
    used.update(nm.lower() for nm in names)
    defs.append(laspy.ExtraBytesParams(name='NDVI', type=np.float32)); used.add('ndvi')
    for key, a in quality.items():
        defs.append(laspy.ExtraBytesParams(name=key, type=a.dtype)); used.add(key.lower())
    mappings, assigned = [], set()
    for name, a in fields.items():
        standard = _LAS_STANDARD.get(_norm_name(name))
        if standard and standard[0] not in assigned:
            dim, low, high = standard
            good = np.all(np.isfinite(a))
            if low is not None: good &= bool(np.all(np.mod(a, 1) == 0) and a.min() >= low and a.max() <= high)
            if good:
                mappings.append((name, dim)); assigned.add(dim); continue
        dim = _safe_extra_name(name, used)
        dt = a.dtype if a.dtype.kind in 'iuf' and a.dtype.itemsize <= 8 else np.dtype(np.float32)
        if dt.kind == 'f' and dt.itemsize < 4: dt = np.dtype(np.float32)
        defs.append(laspy.ExtraBytesParams(name=dim, type=dt)); mappings.append((name, dim))
    header.add_extra_dims(defs)
    header.vlrs.append(laspy.VLR(user_id='HPF', record_id=1, description='Independent point fusion',
        record_data=json.dumps({'wavelengths_nm': wavelengths.tolist(), 'dimension_names': names,
            'support_type': 'each original deduplicated LiDAR point independently',
            'nominal_image_footprint_pixels': 1, 'spatial_voxel_aggregation': False,
            'point_mode_identifier_m': 0.01,
            'note': 'The 0.01 mode identifier is not a 1 cm spectral resolution.'}).encode('utf-8')))
    rgb_spec = []
    for wl in (650., 550., 450.):
        j = int(np.argmin(abs(wavelengths - wl)))
        a = np.array(fused[:, j], copy=True)
        good = np.isfinite(a)
        lo, hi = np.percentile(a[good], [2, 98]) if good.any() else (0., 1.)
        rgb_spec.append((j, lo, hi)); del a, good
    fmt = check_writer('laz')
    path = OUTPUT_ROOT / Path(PRODUCT_NAME).with_suffix('.' + fmt)
    partial = path.with_name(path.stem + '.partial' + path.suffix)
    with laspy.open(partial, mode='w', header=header, do_compress=(fmt == 'laz')) as writer:
        for first in range(0, n, WRITE_ROWS):
            last = min(first + WRITE_ROWS, n); sl = slice(first, last)
            record = laspy.ScaleAwarePointRecord.zeros(last - first, header=header)
            record.x, record.y, record.z = xyz[sl, 0], xyz[sl, 1], xyz[sl, 2]
            vals = np.array(fused[sl], copy=True)
            for j, nm in enumerate(names): record[nm] = vals[:, j]
            record.NDVI = ndvi[sl]
            for key, a in quality.items(): record[key] = a[sl]
            for source, target in mappings: record[target] = fields[source][sl]
            for channel, (j, lo, hi) in zip(('red', 'green', 'blue'), rgb_spec):
                a = vals[:, j]; good = np.isfinite(a); rgb = np.zeros(last - first, np.uint16)
                rgb[good] = np.clip((a[good] - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8).astype(np.uint16) * 257
                record[channel] = rgb
            writer.write_points(record)
            del record, vals
            # Close/reopen after a bounded block to release resident mapped pages.
            close_map(fused); fused = np.load(spectra_path, mmap_mode='r')
            rss_guard()
            if first // WRITE_ROWS % 20 == 0: print(f'LAZ {last:,}/{n:,}', flush=True)
    with laspy.open(partial) as reader:
        if reader.header.point_count != n: raise ValueError('Output point count differs.')
        for first in sorted({0, n // 2, max(0, n - 128)}):
            count = min(128, n-first)
            reader.seek(first); record = reader.read_points(count)
            for j, nm in enumerate(names):
                np.testing.assert_array_equal(np.asarray(record[nm]), fused[first:first + count, j])
            np.testing.assert_allclose(np.c_[record.x, record.y, record.z], xyz[first:first + count], atol=0.00051, rtol=0)
            np.testing.assert_array_equal(np.asarray(record.point_id), np.arange(first, first + count))
    close_map(fused)
    partial.replace(path)
    return path, {'points_written': n, 'point_record_bytes': header.point_format.size,
                  'file_bytes': path.stat().st_size,
                  'observed_points': int(np.count_nonzero(quality['n_views'])),
                  'clear_observed_points': int(np.count_nonzero(quality['n_clear_views']))}

def main():
    started = time.perf_counter()
    manifest = load_selected_manifest()
    signature, source_spec = fingerprint(manifest)
    n, candidate_rows = validate_sources(manifest)
    test = real_data_self_test(manifest, n)
    if not RUN_FULL_EXPORT:
        print('Full export disabled. Review self_test.json, then set RUN_FULL_EXPORT=True to export.', flush=True)
        return
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    completed = OUTPUT_ROOT / 'fusion_summary.json'
    if completed.exists():
        old = read_json(completed)
        cloud = Path(old['output_pointcloud'])
        if old.get('fingerprint') != signature:
            raise ValueError('Existing product has a different source fingerprint; preserve it and use a new output directory.')
        if old.get('status') == 'complete' and cloud.exists() and cloud.stat().st_size == old['file_bytes']:
            print(f'Completed point product already exists: {cloud}', flush=True); return
        raise ValueError('Existing completion record does not match the saved product.')
    cache = CACHE_ROOT / signature[:20]
    cache.mkdir(parents=True, exist_ok=True)
    atomic_json(cache / 'ownership.json', {'owner': 'hpf-point-fusion', 'fingerprint': signature})
    atomic_json(cache / 'sources.json', source_spec)
    lock = OUTPUT_ROOT / 'point_fusion.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Export lock exists: {lock}. Verify the previous process has stopped before removing its lock.')
    with os.fdopen(fd, 'w') as f: json.dump({'pid': os.getpid(), 'fingerprint': signature}, f)
    try:
        spectra, quality, contributions, state = aggregate(manifest, n, signature, cache)
        if sum(x['observations'] for x in contributions) != candidate_rows:
            raise ValueError('Block accumulation did not cover every source observation exactly once.')
        path, summary = write_cloud(manifest, spectra, quality)
        summary.update({'status': 'complete', 'fingerprint': signature, 'output_pointcloud': str(path),
            'point_spectra': str(spectra), 'point_quality': str(OUTPUT_ROOT / 'point_quality.npz'),
            'source_observation_manifest': str(SOURCE_MANIFEST), 'point_mode_key': FUSION_SCALE,
            'support_type': 'each original deduplicated LiDAR point independently',
            'nominal_image_footprint_pixels': 1, 'spatial_voxel_aggregation': False,
            'physical_bands': N_BANDS, 'wavelengths_nm': manifest['wavelengths_nm'],
            'band_names': manifest['band_names'], 'scenes': len(contributions),
            'excluded_scenes': manifest['excluded_scenes'], 'observations_total': candidate_rows,
            'clear_observations_total': sum(x['clear_observations'] for x in contributions),
            'fusion': 'per-point quality-weighted clear-observation mean; finite-observation fallback only where no clear observation exists',
            'weight': 'existing registration weight times footprint purity; unchanged',
            'quantity': 'multi-view composite of apparent directional reflectance factors (DRF)',
            'independent_spectra_note': 'No averaging between different LiDAR points; sensor footprint still bounds physical spectral resolution.',
            'self_test': test, 'max_block_rss_bytes': state.get('max_rss_bytes'),
            'runtime_s': round(time.perf_counter() - started, 3), 'keep_cache': KEEP_CACHE})
        atomic_json(completed, summary)
        if not KEEP_CACHE:
            expected_root = CACHE_ROOT.resolve()
            target = cache.resolve()
            marker = read_json(target / 'ownership.json')
            if target.parent != expected_root or marker != {'owner': 'hpf-point-fusion', 'fingerprint': signature}:
                raise RuntimeError('Refusing to clean an unverified cache directory.')
            shutil.rmtree(target)
        print(f'Complete: {path}', flush=True)
    finally:
        if lock.exists() and read_json(lock).get('pid') == os.getpid(): lock.unlink()

if __name__ == '__main__':
    main()
