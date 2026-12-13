# -*- coding: utf-8 -*-
"""
opf_hsi.obs —— 高光谱场景清单与观测（位姿）表：读取、列识别、与高光谱数据的名称匹配。

观测表
------
* 单个文件（.xlsx / .xlsm / .xls / .csv / .txt / .tsv），或一个根目录（递归读取其中全部表格文件，
  忽略 Excel 临时文件 ~$*.xlsx）。多个文件中同一景出现多次时，按文件名排序取第一次出现的记录。
* 默认列：#Label、X/Longitude、Y/Latitude、Z/Altitude、方位角、天顶角；GPS时间 可选。
  也识别旧格式列名（相机位置（经度）/（纬度）/（海拔）、观测方位角、观测天顶角）及常见英文列名。
  表头不在第一行时，会在前 20 行中查找含 #Label 的行作为表头；Excel 文件会检查全部工作表。

名称匹配（#Label → 高光谱数据）
------------------------------
#Label 的写法可能变化（如 xxx_PAN.tiff、高光谱全名 xxx_REF、带路径或扩展名），但其中一定含有能与
高光谱数据文件名对应的内容。依次尝试：
  1. 规范化后完全相同（去路径、扩展名，统一大小写与分隔符，去掉 _PAN/_REF 等后缀）；
  2. 整段包含（以 _ 为边界，一方的名称完整出现在另一方中，取最长匹配）；
  3. 数字编号（两者末尾的数字组一致，且一一对应）。
有歧义（同一 #Label 对应多景）时优先选与观测表同一目录树下的数据；仍有歧义则不匹配并在日志中列出。
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

TABLE_EXTS = ('.xlsx', '.xlsm', '.xls', '.csv', '.txt', '.tsv')

LABEL_ALIASES = ['#Label', 'Label', '#Name', 'Name', 'FileName', 'File', 'Image', '文件名', '影像名', '影像', '名称', '标签']
LON_ALIASES = ['X/Longitude', '相机位置（经度）', '相机位置(经度)', 'Longitude', 'Lon', 'Lng', '经度', 'X']
LAT_ALIASES = ['Y/Latitude', '相机位置（纬度）', '相机位置(纬度)', 'Latitude', 'Lat', '纬度', 'Y']
ALT_ALIASES = ['Z/Altitude', '相机位置（海拔）', '相机位置(海拔)', 'Altitude', 'Alt', 'Height', 'Elevation', '海拔', '高程',
               '高度', 'Z']
AZI_ALIASES = ['方位角', '观测方位角', 'Azimuth', 'View Azimuth', 'VAA', 'azimuth_deg']
ZEN_ALIASES = ['天顶角', '观测天顶角', 'Zenith', 'View Zenith', 'VZA', 'zenith_deg']
TIME_ALIASES = ['GPS时间', 'GPS 时间', 'gps时间', 'GPSTime', 'GPS Time', 'GPS_Time', 'acquisition_time', 'DateTime',
                '时间', 'Time']


def _norm_col(s: object) -> str:
    s = str(s).strip().lower()
    s = s.replace('（', '(').replace('）', ')')
    return re.sub(r'[\s_\-:：]+', '', s)


def find_column(columns: Sequence, aliases: Sequence[str]):
    cmap = {}
    for c in columns:
        cmap.setdefault(_norm_col(c), c)
    for a in aliases:
        k = _norm_col(a)
        if k in cmap:
            return cmap[k]
    return None


# =============================================================================
# 表格读取
# =============================================================================
def _read_text_table(p: Path, header) -> pd.DataFrame:
    last = None
    for enc in ('utf-8-sig', 'gb18030'):
        for kw in ({'sep': None, 'engine': 'python'}, {'sep': ','}, {'sep': '\t'}, {'sep': r'\s+', 'engine': 'python'}):
            try:
                df = pd.read_csv(p, encoding=enc, header=header, **kw)
            except UnicodeDecodeError as e:
                last = e
                break                      # 换编码
            except Exception as e:         # noqa: BLE001 分隔符不对，换下一种
                last = e
                continue
            if df.shape[1] >= 3:
                return df
    raise ValueError(f'无法读取表格 {p.name}：{last}')


def _raw_sheets(p: Path, header) -> List[tuple]:
    ext = p.suffix.lower()
    if ext in ('.xlsx', '.xlsm'):
        return list(pd.read_excel(p, sheet_name=None, engine='openpyxl', header=header).items())
    if ext == '.xls':
        return list(pd.read_excel(p, sheet_name=None, engine='xlrd', header=header).items())
    return [('', _read_text_table(p, header))]


def _with_header(df: pd.DataFrame) -> pd.DataFrame | None:
    """df 是 header=None 读入的原始表：在前 20 行里找含 #Label 的行作为表头。"""
    lab = {_norm_col(a) for a in LABEL_ALIASES}
    for i in range(min(20, len(df))):
        row = [_norm_col(v) for v in df.iloc[i].tolist()]
        if any(v in lab for v in row):
            out = df.iloc[i + 1:].copy()
            out.columns = [str(v).strip() for v in df.iloc[i].tolist()]
            return out.reset_index(drop=True)
    return None


def read_observation_table(path: str | Path) -> List[tuple]:
    """返回 [(工作表名, DataFrame)]，DataFrame 已带正确表头（可能为空列表）。"""
    p = Path(path)
    out = []
    for name, raw in _raw_sheets(p, header=None):
        df = _with_header(raw)
        if df is not None and len(df):
            out.append((name, df))
    return out


def list_observation_files(root: str | Path) -> List[Path]:
    root = Path(root)
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
        for fn in sorted(filenames):
            if fn.startswith('~$') or fn.startswith('.'):
                continue
            if Path(fn).suffix.lower() in TABLE_EXTS:
                files.append(Path(dirpath) / fn)
    return files


def _to_float(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64)


def load_observations(source: str | Path, mode: str = 'auto', log=print) -> pd.DataFrame:
    """
    读取观测表。mode: 'file'（单个文件）、'dir'（根目录下的多个文件）或 'auto'（按路径类型判断）。
    返回列：label, x, y, z, azimuth, zenith（可能为 NaN）, gps_time（字符串，可为空）, source_file, row。
    """
    src = Path(str(source))
    if mode == 'auto':
        mode = 'dir' if src.is_dir() else 'file'
    if mode == 'dir':
        if not src.is_dir():
            raise FileNotFoundError(f'观测数据根目录不存在：{src}')
        files = list_observation_files(src)
        if not files:
            raise FileNotFoundError(f'{src} 中没有找到观测表（{"/".join(TABLE_EXTS)}）')
    else:
        if not src.is_file():
            raise FileNotFoundError(f'观测数据文件不存在：{src}')
        files = [src]
    frames = []
    for f in files:
        try:
            sheets = read_observation_table(f)
        except Exception as e:  # noqa: BLE001
            log(f'[01] 观测表 {f.name}：无法读取（{e}），跳过')
            continue
        used = False
        for sheet, df in sheets:
            c_lab = find_column(df.columns, LABEL_ALIASES)
            c_x = find_column(df.columns, LON_ALIASES)
            c_y = find_column(df.columns, LAT_ALIASES)
            c_z = find_column(df.columns, ALT_ALIASES)
            if c_lab is None or c_x is None or c_y is None or c_z is None:
                continue
            c_az = find_column(df.columns, AZI_ALIASES)
            c_ze = find_column(df.columns, ZEN_ALIASES)
            c_t = find_column(df.columns, TIME_ALIASES)
            lab = df[c_lab].astype(str).str.strip()
            ok = lab.ne('') & lab.str.lower().ne('nan')
            out = pd.DataFrame({
                'label': lab, 'x': _to_float(df[c_x]), 'y': _to_float(df[c_y]), 'z': _to_float(df[c_z]),
                'azimuth': _to_float(df[c_az]) if c_az is not None else np.nan,
                'zenith': _to_float(df[c_ze]) if c_ze is not None else np.nan,
                'gps_time': (df[c_t].astype(str).where(df[c_t].notna(), '') if c_t is not None else ''),
                'source_file': str(f), 'row': np.arange(len(df)) + 1,
            })[ok.to_numpy()]
            out = out[np.isfinite(out['x']) & np.isfinite(out['y']) & np.isfinite(out['z'])]
            if len(out):
                frames.append(out)
                used = True
                cols = [c for c in (c_lab, c_x, c_y, c_z, c_az, c_ze, c_t) if c is not None]
                log(f'[01] 观测表 {f.name}{("［" + str(sheet) + "］") if sheet and len(sheets) > 1 else ""}：'
                    f'{len(out)} 行；使用列 {cols}')
        if not used and mode == 'dir':
            log(f'[01] 观测表 {f.name}：缺少 #Label / 坐标列，跳过')
        elif not used:
            raise ValueError(f'{f.name} 中没有找到观测数据（需要 #Label、X/Longitude、Y/Latitude、Z/Altitude 列）')
    if not frames:
        raise ValueError('没有读到任何观测数据（需要 #Label、X/Longitude、Y/Latitude、Z/Altitude 列）')
    obs = pd.concat(frames, ignore_index=True)
    obs['gps_time'] = obs['gps_time'].fillna('').astype(str).replace({'nan': '', 'NaT': '', 'None': ''})
    return obs


# =============================================================================
# 高光谱场景清单
# =============================================================================
_DATA_EXTS = ['.cue', '.CUE', '.bin', '.BIN', '.dat', '.DAT', '.img', '.IMG', '.raw', '.RAW', '.bsq', '.BSQ',
              '.bil', '.BIL', '.bip', '.BIP']


def data_file_for_hdr(hdr: Path) -> Path | None:
    stem = hdr.with_suffix('')
    for s in _DATA_EXTS:
        p = Path(str(stem) + s)
        if p.exists():
            return p
    return stem if stem.exists() and stem.is_file() else None


def _strip_ref(stem: str) -> str:
    m = re.match(r'^(.*?)(_ref)$', stem, flags=re.IGNORECASE)
    return m.group(1) if m else stem


def _safe_id(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', '_', s).strip('._') or 'scene'


def find_envi_scenes(root: str | Path) -> List[Dict]:
    """
    递归查找 ENVI 高光谱数据（*.hdr + 数据文件）。目录中有 *_REF.hdr（反射率）时只用这些。
    返回 [{'scene_id', 'hdr_path', 'data_path', 'name'}]，scene_id 默认是去掉 _REF 的文件名，重名时加上级目录名。
    """
    root = Path(root)
    hdrs = sorted({p.resolve() for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.hdr'},
                  key=lambda x: str(x).lower())
    refs = [h for h in hdrs if h.stem.lower().endswith('_ref')]
    if refs:
        hdrs = refs
    items = []
    for h in hdrs:
        d = data_file_for_hdr(h)
        if d is None:
            continue
        items.append({'hdr_path': str(h), 'data_path': str(d), 'name': h.stem, 'scene_id': _safe_id(_strip_ref(h.stem))})
    seen: Dict[str, int] = {}
    for it in items:
        seen[it['scene_id']] = seen.get(it['scene_id'], 0) + 1
    for it in items:
        if seen[it['scene_id']] > 1:
            rel = Path(it['hdr_path']).parent
            try:
                rel = rel.relative_to(root.resolve())
            except ValueError:
                pass
            it['scene_id'] = _safe_id('__'.join([*rel.parts, it['scene_id']]))
    return items


# =============================================================================
# 名称匹配
# =============================================================================
_EXT_RE = re.compile(r'\.(tiff?|hdr|cue|dat|raw|img|bsq|bil|bip|bin|envi|jpe?g|png|h5|nc)$', re.IGNORECASE)
_SUFFIX_RE = re.compile(r'_(pan|ref|rad|raw|refl|reflectance|radiance|hsi|cube|rgb)$', re.IGNORECASE)


def _norm_name(s: object) -> str:
    s = str(s).strip().replace('\\', '/').split('/')[-1].lower()
    for _ in range(3):
        s2 = _EXT_RE.sub('', s)
        if s2 == s:
            break
        s = s2
    return re.sub(r'[\s\-\.]+', '_', s).strip('_')


def _core(s: str) -> str:
    for _ in range(3):
        s2 = _SUFFIX_RE.sub('', s)
        if s2 == s:
            break
        s = s2
    return s


def _contains(hay: str, needle: str) -> bool:
    if not needle or len(needle) < 3:
        return False
    return re.search(r'(?:^|_)' + re.escape(needle) + r'(?:_|$)', hay) is not None


def _common_dir_depth(a: str, b: str) -> int:
    pa, pb = Path(a).resolve().parent.parts, Path(b).resolve().parent.parts
    n = 0
    for x, y in zip(pa, pb):
        if x.lower() != y.lower():
            break
        n += 1
    return n


def match_observations(obs: pd.DataFrame, scenes: List[Dict], log=print) -> Dict[str, List[int]]:
    """返回 {scene_id: [obs 行号, ...]}（obs 的 index，按出现顺序；第一个为采用的记录，其余为重复记录）。"""
    sc_full = {s['scene_id']: _norm_name(s['name']) for s in scenes}
    sc_core = {sid: _core(v) for sid, v in sc_full.items()}
    sc_data = {s['scene_id']: _norm_name(Path(s['data_path']).name) for s in scenes}
    sc_hdr = {s['scene_id']: s['hdr_path'] for s in scenes}
    digits = {sid: [int(x) for x in re.findall(r'\d+', v)] for sid, v in sc_core.items()}
    by_core: Dict[str, List[str]] = {}
    for sid, v in sc_core.items():
        by_core.setdefault(v, []).append(sid)

    def candidates(label: str):
        lf = _norm_name(label)
        lc = _core(lf)
        # 1. 完全相同
        c = sorted({sid for sid in sc_full if lc == sc_core[sid] or lf == sc_full[sid] or lf == sc_data[sid]})
        if c:
            return c, 'exact'
        # 2. 整段包含（取最长）
        best, blen = [], 0
        for sid in sc_full:
            for key in (sc_core[sid], sc_full[sid]):
                if _contains(lf, key) or _contains(key, lc):
                    ln = min(len(key), len(lc)) if _contains(key, lc) else len(key)
                    if ln > blen:
                        best, blen = [sid], ln
                    elif ln == blen and sid not in best:
                        best.append(sid)
        if best:
            return sorted(best), 'contains'
        # 3. 末尾数字组
        ld = [int(x) for x in re.findall(r'\d+', lc)]
        if ld:
            for k in (3, 2, 1):
                if len(ld) < k:
                    continue
                c = sorted(sid for sid, d in digits.items() if len(d) >= k and d[-k:] == ld[-k:])
                if c:
                    return c, 'digits'
        return [], 'none'

    assign: Dict[str, List[int]] = {}
    kinds: Dict[str, int] = {}
    ambiguous, unmatched, dup = [], [], []
    for idx, r in obs.iterrows():
        cand, kind = candidates(r['label'])
        if len(cand) > 1:  # 歧义：优先与观测表同一目录树下的数据
            depth = {sid: _common_dir_depth(sc_hdr[sid], r['source_file']) for sid in cand}
            mx = max(depth.values())
            cand = [sid for sid in cand if depth[sid] == mx]
        if not cand:
            unmatched.append(r['label'])
            continue
        if len(cand) > 1:
            ambiguous.append((r['label'], cand[:4]))
            continue
        sid = cand[0]
        if sid in assign:
            assign[sid].append(idx)
            dup.append(r['label'])
            continue
        assign[sid] = [idx]
        kinds[kind] = kinds.get(kind, 0) + 1
    n_sc = len(scenes)
    log(f'[01] 观测表与高光谱匹配：{len(assign)}/{n_sc} 景'
        f'（完全一致 {kinds.get("exact", 0)}，名称包含 {kinds.get("contains", 0)}，数字编号 {kinds.get("digits", 0)}）')
    if ambiguous:
        log(f'[01] [WARN] {len(ambiguous)} 条 #Label 对应多个高光谱数据，未使用：{ambiguous[:5]}')
    if dup:
        log(f'[01] {len(dup)} 条观测记录与已匹配的场景重复（多文件时取先出现的记录）')
    if unmatched and len(unmatched) <= 10:
        log(f'[01] 未匹配的 #Label：{unmatched}')
    elif unmatched:
        log(f'[01] 未匹配的 #Label {len(unmatched)} 条，例如 {unmatched[:5]}')
    return assign
