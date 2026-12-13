# -*- coding: utf-8 -*-
"""
opf_hsi.pcio —— 点云读写（PLY / LAS / LAZ / PCD / CSV / TXT / NPY）。

读：read_points(path, keep_fields) → (xyz[N,3] float64, 其余标量字段 dict)
写：write_points(path, xyz, fields, rgb, fmt) → 实际写出的文件路径
    - las/laz：LAS 1.4、点格式 7（含 RGB），坐标比例 1 mm；常见 LiDAR 属性（Intensity、Classification、
      Return_Number、Number_Of_Returns、Gps_Time 等，含 CloudCompare 的 scalar_ 前缀写法）映射为标准字段，
      其余（波段值、质量字段、Tree_ID 等）写为 Extra Bytes；laz 需要 lazrs 或 laszip 后端（pip install lazrs）。
    - ply：二进制小端；pcd：二进制（坐标 float64）；csv/txt：逗号/空格分隔文本。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

SUPPORTED_FORMATS = ('laz', 'las', 'ply', 'pcd', 'csv', 'txt')
_XYZ_RGB = {'x', 'y', 'z', 'red', 'green', 'blue', 'r', 'g', 'b', 'alpha'}

# 源字段名（去掉 scalar_ 前缀、小写）→ LAS 标准字段及取值范围
_LAS_STANDARD = {
    'intensity': ('intensity', 0, 65535),
    'return_number': ('return_number', 0, 15),
    'number_of_returns': ('number_of_returns', 0, 15),
    'classification': ('classification', 0, 255),
    'scanner_channel': ('scanner_channel', 0, 3),
    'user_data': ('user_data', 0, 255),
    'point_source_id': ('point_source_id', 0, 65535),
    'gps_time': ('gps_time', None, None),
}


def _norm_name(name: str) -> str:
    n = str(name)
    if n.lower().startswith('scalar_'):
        n = n[7:]
    return n.lower()


# =============================================================================
# 读
# =============================================================================
def read_points(path: str | Path, keep_fields: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    path = Path(path)
    ext = path.suffix.lower()
    fields: Dict[str, np.ndarray] = {}
    if ext == '.npy':
        a = np.asarray(np.load(path), dtype=np.float64)
        return a[:, :3], fields
    if ext == '.npz':   # hpf_v1：{'xyz': (N,3), 其余一维字段}
        with np.load(path) as z:
            xyz = np.asarray(z['xyz'], dtype=np.float64)
            if keep_fields:
                for k in z.files:
                    if k != 'xyz' and z[k].ndim == 1 and z[k].shape[0] == xyz.shape[0]:
                        fields[k] = np.asarray(z[k])
        return xyz, fields
    if ext == '.ply':
        from plyfile import PlyData
        v = PlyData.read(str(path))['vertex'].data
        xyz = np.column_stack([np.asarray(v[k], np.float64) for k in ('x', 'y', 'z')])
        if keep_fields:
            for name in v.dtype.names:
                if name.lower() not in _XYZ_RGB and v.dtype[name].kind in 'iuf':
                    fields[name] = np.asarray(v[name])
        return xyz, fields
    if ext in ('.las', '.laz'):
        import laspy
        las = laspy.read(str(path))
        xyz = np.column_stack([np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)])
        if keep_fields:
            std = ['intensity', 'return_number', 'number_of_returns', 'classification', 'scan_angle', 'scan_angle_rank',
                   'user_data', 'point_source_id', 'gps_time', 'scanner_channel']
            names = set(las.point_format.dimension_names)
            for d in std:
                if d in names:
                    fields[d] = np.asarray(las[d])
            for d in las.point_format.extra_dimension_names:
                fields[d] = np.asarray(las[d])
        return xyz, fields
    if ext in ('.csv', '.txt', '.xyz', '.pts', '.asc'):
        import pandas as pd
        with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
            first = f.readline()
            second = f.readline()
        skip = 1 if re.fullmatch(r'\s*\d+\s*', first or '') and second.strip() else 0   # .pts 首行为点数
        line = second if skip else first
        sep = ',' if ',' in line else (';' if ';' in line else r'\s+')
        has_header = bool(re.search(r'[A-Za-z]', line))
        df = pd.read_csv(path, sep=sep, header=0 if has_header else None, skiprows=skip, encoding='utf-8-sig')
        if has_header:
            cols = {str(c).lower().lstrip('/').strip(): c for c in df.columns}
            if all(k in cols for k in ('x', 'y', 'z')):
                xyz = df[[cols['x'], cols['y'], cols['z']]].to_numpy(np.float64)
                if keep_fields:
                    for c in df.columns:
                        if str(c).lower().lstrip('/').strip() not in _XYZ_RGB and np.issubdtype(df[c].dtype, np.number):
                            fields[str(c).lstrip('/').strip()] = df[c].to_numpy()
                return xyz, fields
        xyz = df.iloc[:, :3].to_numpy(np.float64)   # 无表头：前三列为 xyz
        return xyz, fields
    if ext == '.pcd':
        return _read_pcd(path, keep_fields)
    raise ValueError(f'不支持的点云格式：{path}（支持 ply/las/laz/pcd/csv/txt/xyz/pts/npy/npz）')


def _read_pcd(path: Path, keep_fields: bool):
    with open(path, 'rb') as f:
        header = {}
        while True:
            line = f.readline().decode('ascii', errors='ignore').strip()
            if not line or line.startswith('#'):
                continue
            k, _, v = line.partition(' ')
            header[k.upper()] = v.split()
            if k.upper() == 'DATA':
                break
        names = header['FIELDS']
        sizes = [int(x) for x in header['SIZE']]
        types = header['TYPE']
        counts = [int(x) for x in header.get('COUNT', ['1'] * len(names))]
        n = int(header['POINTS'][0])
        kind = {'F': 'f', 'I': 'i', 'U': 'u'}
        dt = np.dtype([(nm, f'<{kind[t]}{sz}') if c == 1 else (nm, f'<{kind[t]}{sz}', (c,))
                       for nm, sz, t, c in zip(names, sizes, types, counts)])
        mode = header['DATA'][0].lower()
        if mode == 'binary':
            a = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
        elif mode == 'ascii':
            a = np.loadtxt(f, dtype=dt, max_rows=n)
        else:
            raise ValueError('不支持压缩的 PCD（binary_compressed），请转为 binary 或 ascii')
    xyz = np.column_stack([np.asarray(a[k], np.float64) for k in ('x', 'y', 'z')])
    fields = {k: np.asarray(a[k]) for k in names if keep_fields and k.lower() not in _XYZ_RGB and k != 'rgb'}
    return xyz, fields


# =============================================================================
# 写
# =============================================================================
def check_writer(fmt: str) -> str:
    """运行前检查输出格式的依赖；返回实际将写出的格式（laz 无压缩后端时为 las）。"""
    fmt = resolve_format(fmt)
    if fmt in ('las', 'laz'):
        try:
            import laspy
        except ImportError as exc:
            raise SystemExit('输出 las/laz 需要 laspy：pip install "laspy[lazrs]"（或把 output.pointcloud_format 改为 ply）') from exc
        if fmt == 'laz' and not any(b.is_available() for b in laspy.LazBackend):
            print('[WARN] 未安装 LAZ 压缩后端（pip install lazrs），融合点云将输出为未压缩的 las', flush=True)
            return 'las'
    return fmt


def resolve_format(fmt: str | None, path: str | Path | None = None) -> str:
    f = (fmt or (Path(path).suffix.lstrip('.') if path else '') or 'laz').lower().lstrip('.')
    if f not in SUPPORTED_FORMATS:
        raise ValueError(f'不支持的输出点云格式 {fmt!r}，可选：{", ".join(SUPPORTED_FORMATS)}')
    return f


def write_points(path: str | Path, xyz: np.ndarray, fields: Dict[str, np.ndarray],
                 rgb: np.ndarray | None = None, fmt: str | None = None) -> Path:
    """写点云，返回实际写出的路径（laz 无压缩后端时退回 las 并在文件名上体现）。"""
    fmt = resolve_format(fmt, path)
    path = Path(path).with_suffix('.' + fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float64)
    if fmt in ('las', 'laz'):
        return _write_las(path, xyz, fields, rgb, compress=(fmt == 'laz'))
    if fmt == 'ply':
        from opf_hsi.plyio import write_binary_vertex_ply
        out = {'x': xyz[:, 0], 'y': xyz[:, 1], 'z': xyz[:, 2]}
        for k, v in fields.items():
            out[k] = np.asarray(v)
        if rgb is not None:
            out.update({'red': rgb[:, 0].astype(np.uint8), 'green': rgb[:, 1].astype(np.uint8),
                        'blue': rgb[:, 2].astype(np.uint8)})
        write_binary_vertex_ply(str(path), out)
        return path
    if fmt == 'pcd':
        return _write_pcd(path, xyz, fields, rgb)
    return _write_text(path, xyz, fields, rgb, sep=',' if fmt == 'csv' else ' ')


def _safe_extra_name(name: str, used: set) -> str:
    n = re.sub(r'[^0-9A-Za-z_]+', '_', str(name))
    if n.lower().startswith('scalar_'):
        n = n[7:]
    n = n[:32] or 'field'
    base, k = n, 1
    if n.lower() in used:
        n = base[:28] + '_src'
    while n.lower() in used:
        suffix = f'_{k}'
        n = base[:32 - len(suffix)] + suffix
        k += 1
    used.add(n.lower())
    return n


def _write_las(path: Path, xyz: np.ndarray, fields: Dict[str, np.ndarray], rgb: np.ndarray | None,
               compress: bool) -> Path:
    import laspy
    header = laspy.LasHeader(point_format=7, version='1.4')
    header.scales = np.array([0.001, 0.001, 0.001])
    finite = np.all(np.isfinite(xyz), axis=1)
    mins = np.nanmin(xyz[finite], axis=0) if np.any(finite) else np.zeros(3)
    header.offsets = np.floor(mins)
    std_names = set(header.point_format.dimension_names)
    used = {n.lower() for n in std_names}
    standard: Dict[str, np.ndarray] = {}
    extra = []
    for name, arr in fields.items():
        a = np.asarray(arr)
        key = _norm_name(name)
        if key in _LAS_STANDARD and _LAS_STANDARD[key][0] not in standard:
            dim, lo, hi = _LAS_STANDARD[key]
            if lo is None:
                if np.all(np.isfinite(a)):
                    standard[dim] = a.astype(np.float64)
                    continue
            elif np.all(np.isfinite(a)) and np.all(np.mod(a, 1) == 0) and a.min() >= lo and a.max() <= hi:
                standard[dim] = a.astype(np.int64)
                continue
        ename = _safe_extra_name(name, used)
        dt = a.dtype if a.dtype.kind in 'iuf' and a.dtype.itemsize <= 8 else np.dtype(np.float32)
        if dt.kind == 'f' and dt.itemsize < 4:
            dt = np.dtype(np.float32)
        extra.append((ename, a, dt))
    if extra:
        header.add_extra_dims([laspy.ExtraBytesParams(name=n, type=dt) for n, _, dt in extra])
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for dim, a in standard.items():
        las[dim] = a
    for n, a, dt in extra:
        las[n] = a.astype(dt)
    if rgb is not None:
        c = np.asarray(rgb, dtype=np.uint16) * 257
        las.red, las.green, las.blue = c[:, 0], c[:, 1], c[:, 2]
    if compress:
        backends = [b for b in laspy.LazBackend if b.is_available()]
        if not backends:
            fallback = path.with_suffix('.las')
            print(f'[WARN] 未安装 LAZ 压缩后端（pip install lazrs），改为输出未压缩的 {fallback.name}', flush=True)
            las.write(str(fallback))
            return fallback
        las.write(str(path), laz_backend=backends[0])
        return path
    las.write(str(path))
    return path


def _write_pcd(path: Path, xyz: np.ndarray, fields: Dict[str, np.ndarray], rgb: np.ndarray | None) -> Path:
    cols = [('x', xyz[:, 0].astype('<f8')), ('y', xyz[:, 1].astype('<f8')), ('z', xyz[:, 2].astype('<f8'))]
    if rgb is not None:
        c = np.asarray(rgb, dtype=np.uint32)
        packed = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
        cols.append(('rgb', packed.astype('<u4')))
    used = {'x', 'y', 'z', 'rgb'}
    for name, a in fields.items():
        a = np.asarray(a)
        n = _safe_extra_name(name, used)
        cols.append((n, a.astype('<f8') if a.dtype.itemsize > 4 and a.dtype.kind == 'f' else
                     (a.astype('<f4') if a.dtype.kind == 'f' else a.astype('<i4'))))
    dt = np.dtype([(n, a.dtype) for n, a in cols])
    rec = np.empty(len(xyz), dtype=dt)
    for n, a in cols:
        rec[n] = a
    kinds = {'f': 'F', 'i': 'I', 'u': 'U'}
    hdr = ['# .PCD v0.7 - Point Cloud Data file format (hpf_v4)', 'VERSION 0.7',
           'FIELDS ' + ' '.join(n for n, _ in cols),
           'SIZE ' + ' '.join(str(a.dtype.itemsize) for _, a in cols),
           'TYPE ' + ' '.join(kinds[a.dtype.kind] for _, a in cols),
           'COUNT ' + ' '.join('1' for _ in cols),
           f'WIDTH {len(xyz)}', 'HEIGHT 1', 'VIEWPOINT 0 0 0 1 0 0 0', f'POINTS {len(xyz)}', 'DATA binary']
    with open(path, 'wb') as f:
        f.write(('\n'.join(hdr) + '\n').encode('ascii'))
        f.write(rec.tobytes())
    return path


def _write_text(path: Path, xyz: np.ndarray, fields: Dict[str, np.ndarray], rgb: np.ndarray | None,
                sep: str) -> Path:
    import pandas as pd
    df = pd.DataFrame({'x': xyz[:, 0], 'y': xyz[:, 1], 'z': xyz[:, 2]})
    if rgb is not None:
        df['red'], df['green'], df['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    for name, a in fields.items():
        df[name] = np.asarray(a)
    df.to_csv(path, index=False, sep=sep, float_format='%.6f', encoding='utf-8')
    return path
