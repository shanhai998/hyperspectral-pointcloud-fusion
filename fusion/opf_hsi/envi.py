# -*- coding: utf-8 -*-
"""opf_hsi.envi —— ENVI 头文件解析与立方体按波段读取（BSQ/BIL/BIP）。"""
from typing import Dict

import numpy as np


def parse_envi_hdr(hdr_path: str) -> Dict[str, object]:
    import re

    with open(hdr_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    text = text.replace('\r\n', '\n')
    # v4：去掉首行魔数 "ENVI"，否则它会与下一行的键名粘连（例如 'envi\nsamples'）。
    text = re.sub(r'^\s*ENVI[ \t]*\n', '', text, count=1)
    pattern = re.compile(r'^\s*([^=]+?)\s*=\s*(\{.*?\}|[^\n]+)\s*$', re.M | re.S)
    items: Dict[str, object] = {}
    for m in pattern.finditer(text):
        key = m.group(1).strip().lower()
        val = m.group(2).strip()
        if val.startswith('{') and val.endswith('}'):
            inner = val[1:-1].strip()
            parts = [p.strip() for p in inner.replace('\n', ' ').split(',') if p.strip()]
            parsed = []
            for p in parts:
                try:
                    if '.' in p or 'e' in p.lower():
                        parsed.append(float(p))
                    else:
                        parsed.append(int(p))
                except Exception:
                    parsed.append(p)
            items[key] = parsed
        else:
            try:
                if '.' in val or 'e' in val.lower():
                    items[key] = float(val)
                else:
                    items[key] = int(val)
            except Exception:
                items[key] = val
    return items


def wavelength_list_from_hdr(hdr: Dict[str, object]) -> list[float]:
    wav = hdr.get('wavelength', [])
    if isinstance(wav, list):
        out = []
        for v in wav:
            try:
                out.append(float(v))
            except Exception:
                pass
        return out
    return []


def envi_dtype_to_numpy(data_type: int) -> np.dtype:
    table = {
        1: np.uint8,
        2: np.int16,
        3: np.int32,
        4: np.float32,
        5: np.float64,
        12: np.uint16,
        13: np.uint32,
        14: np.int64,
        15: np.uint64,
    }
    if int(data_type) not in table:
        raise ValueError(f'暂不支持 ENVI data type = {data_type}')
    return np.dtype(table[int(data_type)])


class EnviCube:
    """
    ENVI 立方体的只读句柄。BSQ 按波段直接 seek + 读取（不使用 memmap，避免 Windows 下多进程
    memmap 的不稳定并减少句柄占用）；BIL/BIP 用 memmap 做跨步读取。
    """

    def __init__(self, info: Dict[str, object]):
        dtype = envi_dtype_to_numpy(int(info['data_type']))
        self.dtype = dtype.newbyteorder('>' if int(info.get('byte_order', 0)) == 1 else '<')
        self.S, self.L, self.B = int(info['samples']), int(info['lines']), int(info['bands'])
        inter = str(info.get('interleave', 'bsq')).strip().lower()
        self.interleave = inter if inter in ('bil', 'bip') else 'bsq'
        self.path = str(info['data_path'])
        self.offset = int(info.get('header_offset', 0))
        self._mm = None

    def read_band(self, band_index: int) -> np.ndarray:
        """读取一个波段平面（0-based），返回 float32 (lines, samples)。"""
        i = int(band_index)
        if not 0 <= i < self.B:
            raise IndexError(f'波段索引越界: {i}（共 {self.B} 个波段）')
        if self.interleave == 'bsq':
            n = self.L * self.S
            with open(self.path, 'rb') as f:
                f.seek(self.offset + i * n * self.dtype.itemsize)
                a = np.fromfile(f, dtype=self.dtype, count=n)
            if a.size != n:
                raise IOError(f'读取 {self.path} 第 {i + 1} 波段失败（文件长度不足）')
            return a.reshape(self.L, self.S).astype(np.float32)
        if self._mm is None:
            shape = (self.L, self.B, self.S) if self.interleave == 'bil' else (self.L, self.S, self.B)
            self._mm = np.memmap(self.path, dtype=self.dtype, mode='r', offset=self.offset, shape=shape)
        if self.interleave == 'bil':
            return np.asarray(self._mm[:, i, :], dtype=np.float32)
        return np.asarray(self._mm[:, :, i], dtype=np.float32)

    def close(self) -> None:
        self._mm = None


def open_cube(info: Dict[str, object]) -> tuple[EnviCube, str]:
    """按头文件信息打开 ENVI 立方体，返回 (cube, interleave)，支持 BSQ/BIL/BIP。"""
    cube = EnviCube(info)
    return cube, cube.interleave


def read_band(cube: EnviCube, interleave: str, band_index: int) -> np.ndarray:
    """读取一个波段平面（0-based），返回 float32 (lines, samples)。"""
    return cube.read_band(band_index)


def bilinear_sample(plane: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """在像素中心为整数坐标的约定下，对单个平面做双线性插值（越界处截断到边缘）。"""
    H, W = plane.shape
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    wx = (u - x0).astype(np.float32)
    wy = (v - y0).astype(np.float32)
    x0c = np.clip(x0, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    x1c = np.clip(x0 + 1, 0, W - 1)
    y1c = np.clip(y0 + 1, 0, H - 1)
    top = plane[y0c, x0c] * (1.0 - wx) + plane[y0c, x1c] * wx
    bot = plane[y1c, x0c] * (1.0 - wx) + plane[y1c, x1c] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)
