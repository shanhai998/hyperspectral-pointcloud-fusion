# -*- coding: utf-8 -*-
"""
opf_hsi.registration — 无地面控制点（GCP-free）的多角度高光谱帧—LiDAR 点云自动配准
=================================================================================

v3 只用人工点选的塔顶/塔底两个点求每景 3 自由度旋转修正。塔身泛光、塔底遮挡、
点云里塔的范围不好圈定，使这两个“控制点”本身就有数像素到数十像素的误差；
而且只修旋转不修位置，GNSS 位置误差和高程基准差造成的“随深度变化的视差”
无法消除。

v4 的做法是把整片 LiDAR 点云当作控制，而不是依赖某一个目标：

0. 初值（无人工干预）
   GNSS 位置 + BRDF 表的观测天顶/方位角给出初始位姿（真实误差约 200 px）。在扩大视场的
   合成画布上对真实影像做“旋转 × 平移”粗搜索（掩膜 NCC：只在点云有渲染的重叠区计算，
   大倾角影像的远处超出点云范围也不会产生伪峰），保留前几个候选逐一精化，按精化后的
   全局 NCC 择优；错误候选不收敛（NCC≈0），正确候选 NCC 明显更高。

1. 结构渲染（structure render）
   用当前位姿把点云按 z-buffer 渲染到像面；按每景的太阳方向做阴影图
   （shadow map，软阴影 exp(-Δh/τ)）并叠加法向朗伯项，得到“合成亮度图”。
   林冠影像的亮暗格局主要由受光/阴影决定，而这一格局完全由三维结构和太阳
   方向决定，因此合成图与真实 NIR 影像在空间上稳定相关，可用于绝对配准。

2. 局部对比度归一化（LCN）+ 分块 NCC 模板匹配
   真实影像与合成影像都做掩膜感知的 LCN，消除增益、偏置和 BRDF 引起的低频
   亮度差异；在规则网格上做模板匹配（亚像素抛物线拟合 + 唯一性检验），每个
   匹配给出“真实像素 (u, v) ↔ 点云三维坐标 X”的 2D–3D 对应。

3. 稳健位姿解算（旋转 + 位置）
   以 2D–3D 对应为观测，最小化重投影误差（稳健核），并对相机位置施加 GNSS
   先验；位置和旋转同时解，消除 v3 “只修旋转”留下的深度相关视差。

4. 多景联合平差（结构固定的无 GCP 光束法平差）
   全部场景共享同一相机内参：焦距（FOV 比例）、径向畸变 k1(、k2)、可选主点；
   GNSS 位置建模为 C_k = Rz(θ)·C_k^GNSS + b + δ_k：b 为所有景共有的系统偏差
   （如椭球高与正常高的高程基准差），θ 为 GNSS 投影坐标与点云坐标系之间的水平旋转，
   δ_k 为逐景随机误差（带先验约束）。

5. 多视角纹理自举（texture bootstrap）
   结构配准后，把各景 NIR 值投到点云上取多视角中位数，得到与传感器同模态的
   “点云纹理”，再渲染回每景做更精细的匹配与联合平差，迭代数次。结构阶段未通过
   质量判定的场景，用该纹理重新做初值搜索与配准（“救回”）。

6. 精确的同名点几何
   匹配得到的是“模板中心像元”的位移；其三维坐标取该像元视线与 z-buffer 深度的交点（精确反投影），
   而不是像元上渲染的离散点（离散点的真实投影与像元中心相差可达半个像元，溅射填充处更大）。

7. 局部位移场（非刚性残差）
   刚性相机模型解决不了的平滑残差位移：树冠随风晃动（相邻两景相隔十几秒）、LiDAR 与影像采集时刻不同等。
   以最终相机渲染点云纹理做密集匹配，残差平滑成位移场 D(u, v)（高斯归一化卷积，σ≈24 px）；
   用加了位移场的采样重建纹理后再估计一次。03 步取值位置 = 刚性投影 + D。

8. 精度评估
   内点残差、空间分块交叉验证的留出残差（留出区域的匹配点不参与拟合）、位移场的棋盘格留出检验、
   多视角一致性，以及不依赖点云纹理的独立检验：相邻两景经点云表面互相重采样后的同名点相对误差。

坐标约定与 v3 相同：相机坐标 x 向右、y 向下、z 沿光轴；world_to_camera_R 的三行
分别是 right/down/forward；像素中心位于整数坐标，默认主点 ((W-1)/2, (H-1)/2)。
所有内部计算在“局部坐标”（世界坐标减去半球中心）中进行，以保证数值精度。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

try:  # OpenCV 提供快速的模板匹配、缩放和高斯滤波。
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - depends on the user environment
    raise ImportError(
        'opf_hsi.registration 需要 opencv-python（cv2）。请在 hpf 环境中执行: '
        'pip install opencv-python'
    ) from exc


# =============================================================================
# 相机模型
# =============================================================================
@dataclass
class CameraIntrinsics:
    """针孔 + 径向畸变相机。像素中心在整数坐标，与 v3 保持一致。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    flip_u: bool = False
    flip_v: bool = False

    @classmethod
    def from_camera_model(cls, cm: dict) -> 'CameraIntrinsics':
        width = int(cm['image_width'])
        height = int(cm['image_height'])
        fov_h = math.radians(float(cm['fov_h_deg']))
        fov_v = math.radians(float(cm['fov_v_deg']))
        fx = ((width - 1.0) * 0.5) / math.tan(fov_h * 0.5)
        fy = ((height - 1.0) * 0.5) / math.tan(fov_v * 0.5)
        cx = cm.get('cx_px', None)
        cy = cm.get('cy_px', None)
        cx = (width - 1.0) * 0.5 if cx is None or not np.isfinite(float(cx)) else float(cx)
        cy = (height - 1.0) * 0.5 if cy is None or not np.isfinite(float(cy)) else float(cy)
        return cls(
            width=width,
            height=height,
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            k1=float(cm.get('k1', 0.0) or 0.0),
            k2=float(cm.get('k2', 0.0) or 0.0),
            flip_u=bool(cm.get('flip_u', False)),
            flip_v=bool(cm.get('flip_v', False)),
        )

    def scaled(self, scale: float) -> 'CameraIntrinsics':
        """把全分辨率内参换算到缩放影像（像素中心约定：u_s = (u+0.5)*s-0.5）。"""
        s = float(scale)
        width = max(1, int(round(self.width * s)))
        height = max(1, int(round(self.height * s)))
        sx = width / float(self.width)
        sy = height / float(self.height)
        return replace(
            self,
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
        )

    def with_updates(self, focal_scale: float = 1.0, k1: float | None = None, k2: float | None = None,
                     dcx: float = 0.0, dcy: float = 0.0) -> 'CameraIntrinsics':
        return replace(
            self,
            fx=self.fx * float(focal_scale),
            fy=self.fy * float(focal_scale),
            cx=self.cx + float(dcx),
            cy=self.cy + float(dcy),
            k1=self.k1 if k1 is None else float(k1),
            k2=self.k2 if k2 is None else float(k2),
        )

    def to_camera_model_fields(self) -> dict:
        """写回 scene_meta['camera_model'] 的字段（fov 由焦距反算）。"""
        fov_h = 2.0 * math.degrees(math.atan(((self.width - 1.0) * 0.5) / self.fx))
        fov_v = 2.0 * math.degrees(math.atan(((self.height - 1.0) * 0.5) / self.fy))
        return {
            'fov_h_deg': float(fov_h),
            'fov_v_deg': float(fov_v),
            'cx_px': float(self.cx),
            'cy_px': float(self.cy),
            'k1': float(self.k1),
            'k2': float(self.k2),
        }


def project_camera_points(pc: np.ndarray, intr: CameraIntrinsics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """相机坐标 (N,3) → 像素 (u, v)，返回 (u, v, z)。z<=0 或畸变折返处为 NaN。"""
    pc = np.asarray(pc)
    z = pc[:, 2].astype(np.float64)
    ok = z > 1e-6
    zs = np.where(ok, z, 1.0)
    xn = pc[:, 0] / zs
    yn = pc[:, 1] / zs
    if intr.k1 != 0.0 or intr.k2 != 0.0:
        r2 = xn * xn + yn * yn
        radial = 1.0 + intr.k1 * r2 + intr.k2 * r2 * r2
        ok &= (1.0 + 3.0 * intr.k1 * r2 + 5.0 * intr.k2 * r2 * r2) > 0.05
        xn = xn * radial
        yn = yn * radial
    u = intr.fx * xn + intr.cx
    v = intr.fy * yn + intr.cy
    if intr.flip_u:
        u = (intr.width - 1.0) - u
    if intr.flip_v:
        v = (intr.height - 1.0) - v
    u = np.where(ok, u, np.nan)
    v = np.where(ok, v, np.nan)
    return u, v, z


def project_points(points: np.ndarray, R: np.ndarray, C: np.ndarray, intr: CameraIntrinsics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """世界(局部)坐标 → 像素。R 为 world_to_camera，C 为相机中心。"""
    pc = (np.asarray(points, dtype=np.float64) - np.asarray(C, dtype=np.float64)[None, :]) @ np.asarray(R, dtype=np.float64).T
    return project_camera_points(pc, intr)


def unproject_pixels(u, v, intr: CameraIntrinsics) -> Tuple[np.ndarray, np.ndarray]:
    """像素 (u, v) → 归一化相机坐标 (x/z, y/z)，含径向畸变的迭代反解与翻转。"""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if intr.flip_u:
        u = (intr.width - 1.0) - u
    if intr.flip_v:
        v = (intr.height - 1.0) - v
    xd = (u - intr.cx) / intr.fx
    yd = (v - intr.cy) / intr.fy
    xn, yn = xd.copy(), yd.copy()
    if intr.k1 != 0.0 or intr.k2 != 0.0:
        for _ in range(12):
            r2 = xn * xn + yn * yn
            radial = 1.0 + intr.k1 * r2 + intr.k2 * r2 * r2
            xn = xd / radial
            yn = yd / radial
    return xn, yn


def backproject_pixels(u, v, depth, R: np.ndarray, C: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
    """像素 + 相机 z 深度 → 世界(局部)坐标 (N,3)。"""
    xn, yn = unproject_pixels(u, v, intr)
    z = np.asarray(depth, dtype=np.float64)
    pc = np.column_stack([xn * z, yn * z, z])
    return pc @ np.asarray(R, dtype=np.float64) + np.asarray(C, dtype=np.float64)[None, :]


def rotation_left_update(R0: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """R = exp([ω]×) · R0，ω 在相机坐标系中（与 v3 的 R_corr @ R_wc 约定一致）。"""
    return Rotation.from_rotvec(np.asarray(omega, dtype=np.float64)).as_matrix() @ np.asarray(R0, dtype=np.float64)


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    dR = np.asarray(R_a, dtype=np.float64) @ np.asarray(R_b, dtype=np.float64).T
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())))


# =============================================================================
# 点云准备：体素下采样、法向、太阳可见度
# =============================================================================
def voxel_downsample(xyz: np.ndarray, voxel_m: float, chunk: int = 2_000_000) -> np.ndarray:
    """体素质心下采样（float64）。voxel_m<=0 时原样返回。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    if voxel_m is None or float(voxel_m) <= 0.0 or xyz.shape[0] == 0:
        return xyz.copy()
    v = float(voxel_m)
    mins = xyz.min(axis=0)
    ijk = np.floor((xyz - mins[None, :]) / v).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    uniq, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, minlength=uniq.size).astype(np.float64)
    out = np.empty((uniq.size, 3), dtype=np.float64)
    for d in range(3):
        out[:, d] = np.bincount(inverse, weights=xyz[:, d], minlength=uniq.size) / counts
    return out


def estimate_normals(xyz: np.ndarray, k: int = 16, chunk: int = 200_000, workers: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """PCA 法向（朝上翻转）与平面置信度 1-λ0/Σλ。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    n = xyz.shape[0]
    k = int(max(4, min(k, n)))
    tree = cKDTree(xyz, leafsize=32, balanced_tree=False, compact_nodes=False)
    normals = np.zeros((n, 3), dtype=np.float32)
    conf = np.zeros(n, dtype=np.float32)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        _, idx = tree.query(xyz[i0:i1], k=k, workers=max(1, int(workers)))
        nb = xyz[idx]
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum('nki,nkj->nij', nb, nb) / max(1, k - 1)
        vals, vecs = np.linalg.eigh(cov)
        nrm = vecs[:, :, 0]
        nrm = nrm * np.where(nrm[:, 2:3] < 0.0, -1.0, 1.0)
        normals[i0:i1] = nrm.astype(np.float32)
        vals = np.maximum(vals, 0.0)
        s = vals.sum(axis=1)
        c = np.where(s > 1e-12, 1.0 - vals[:, 0] / np.maximum(s, 1e-12), 0.0)
        conf[i0:i1] = np.clip(c, 0.0, 1.0).astype(np.float32)
    return normals, conf


def _sun_frame(sun_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(sun_dir, dtype=np.float64)
    s = s / max(1e-12, float(np.linalg.norm(s)))
    ref = np.array([0.0, 0.0, 1.0]) if abs(s[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, s)
    e1 /= max(1e-12, float(np.linalg.norm(e1)))
    e2 = np.cross(s, e1)
    return s, e1, e2


def sun_visibility(points: np.ndarray, sun_dir: np.ndarray, grid_m: float = 0.10,
                   tau_m: float = 0.5, dilate_cells: int = 1) -> np.ndarray:
    """
    软阴影：沿太阳方向做正射“阴影图”，记录每个格网最靠近太阳的高度 h_max；
    点的受光度 = exp(-(h_max - h)/τ)。τ 描述光在冠层内的衰减深度（米）。
    """
    s, e1, e2 = _sun_frame(sun_dir)
    P = np.asarray(points, dtype=np.float64)
    a = P @ e1
    b = P @ e2
    h = P @ s
    g = float(grid_m)
    ia = np.floor((a - a.min()) / g).astype(np.int64)
    ib = np.floor((b - b.min()) / g).astype(np.int64)
    na = int(ia.max()) + 1
    nb = int(ib.max()) + 1
    flat = ib * na + ia
    hmax = np.full(na * nb, -np.inf, dtype=np.float64)
    np.maximum.at(hmax, flat, h)
    hmax = hmax.reshape(nb, na)
    if dilate_cells > 0:
        hmax = ndimage.maximum_filter(hmax, size=2 * int(dilate_cells) + 1, mode='nearest')
    depth = np.maximum(hmax.reshape(-1)[flat] - h, 0.0)
    return np.exp(-depth / max(1e-6, float(tau_m))).astype(np.float32)


def structure_shading(points: np.ndarray, normals: np.ndarray, normal_conf: np.ndarray,
                      sun_dir: np.ndarray | None, grid_m: float = 0.10, tau_m: float = 0.5,
                      lambert_weight: float = 0.5, ambient: float = 0.08) -> np.ndarray:
    """
    由三维结构 + 太阳方向合成的点亮度（无反照率）。
      shade = vis_sun * ((1-w) + w * max(0, n·s)) + ambient * (0.5 + 0.5 n_z)
    法向置信度低（冠层内体散射）时朗伯项退化为常数。
    """
    n = np.asarray(normals, dtype=np.float64)
    conf = np.clip(np.asarray(normal_conf, dtype=np.float64), 0.0, 1.0)
    amb = ambient * (0.5 + 0.5 * np.clip(n[:, 2], -1.0, 1.0))
    if sun_dir is None or not np.all(np.isfinite(sun_dir)) or float(np.linalg.norm(sun_dir)) < 1e-6:
        return (0.6 + 0.4 * np.clip(n[:, 2], 0.0, 1.0) + amb).astype(np.float32)
    s = np.asarray(sun_dir, dtype=np.float64)
    s = s / np.linalg.norm(s)
    vis = sun_visibility(points, s, grid_m=grid_m, tau_m=tau_m).astype(np.float64)
    lam = np.clip(n @ s, 0.0, 1.0)
    w = float(lambert_weight) * conf
    shade = vis * ((1.0 - w) + w * lam) + amb
    return shade.astype(np.float32)


# =============================================================================
# 渲染（z-buffer + 孔洞/穿透修复）
# =============================================================================
@dataclass
class RenderResult:
    index: np.ndarray          # (H, W) int32，可见点编号，-1 为空
    depth: np.ndarray          # (H, W) float32，相机 z，空为 +inf
    images: Dict[str, np.ndarray] = field(default_factory=dict)  # 属性图，空为 NaN

    def valid(self) -> np.ndarray:
        return self.index >= 0


def render_points(points: np.ndarray, R: np.ndarray, C: np.ndarray, intr: CameraIntrinsics,
                  attrs: Dict[str, np.ndarray] | None = None, splat_px: int = 1,
                  depth_tol_rel: float = 0.015, depth_tol_abs: float = 0.4,
                  min_range_m: float = 0.5, point_mask: np.ndarray | None = None) -> RenderResult:
    """
    点云 z-buffer 渲染。splat_px>0 时，以 (2r+1)^2 邻域内“最近深度”的点填补空洞，
    并替换“透过前景空隙看到的背景点”（深度大于邻域最小深度 + 容差）。
    """
    H, W = int(intr.height), int(intr.width)
    P = np.asarray(points)
    u, v, z = project_points(P, R, C, intr)
    ok = np.isfinite(u) & np.isfinite(v) & (z > float(min_range_m))
    ok &= (u > -0.5) & (u < W - 0.5) & (v > -0.5) & (v < H - 0.5)
    if point_mask is not None:
        ok &= np.asarray(point_mask, dtype=bool)
    ids = np.flatnonzero(ok).astype(np.int64)
    index = np.full((H, W), -1, dtype=np.int32)
    depth = np.full((H, W), np.inf, dtype=np.float32)
    if ids.size:
        iu = np.clip(np.rint(u[ids]).astype(np.int64), 0, W - 1)
        iv = np.clip(np.rint(v[ids]).astype(np.int64), 0, H - 1)
        pix = iv * W + iu
        zz = z[ids]
        order = np.lexsort((zz, pix))
        pix_s = pix[order]
        first = np.ones(pix_s.size, dtype=bool)
        first[1:] = pix_s[1:] != pix_s[:-1]
        sel = order[first]
        index.reshape(-1)[pix[sel]] = ids[sel].astype(np.int32)
        depth.reshape(-1)[pix[sel]] = zz[sel].astype(np.float32)

    r = int(max(0, splat_px))
    if r > 0 and ids.size:
        best_d = depth.copy()
        best_i = index.copy()
        pad_d = np.pad(depth, r, mode='constant', constant_values=np.inf)
        pad_i = np.pad(index, r, mode='constant', constant_values=-1)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                if dx * dx + dy * dy > r * r + r:  # 近似圆形邻域
                    continue
                d_nb = pad_d[r + dy:r + dy + H, r + dx:r + dx + W]
                i_nb = pad_i[r + dy:r + dy + H, r + dx:r + dx + W]
                closer = d_nb < best_d
                best_d = np.where(closer, d_nb, best_d)
                best_i = np.where(closer, i_nb, best_i)
        tol = depth_tol_abs + depth_tol_rel * best_d
        replace_mask = (index < 0) | (depth > best_d + tol)
        index = np.where(replace_mask, best_i, index).astype(np.int32)
        depth = np.where(replace_mask, best_d, depth).astype(np.float32)

    images: Dict[str, np.ndarray] = {}
    if attrs:
        valid = index >= 0
        safe = np.where(valid, index, 0)
        for name, arr in attrs.items():
            a = np.asarray(arr)
            img = np.full((H, W), np.nan, dtype=np.float32)
            img[valid] = a[safe[valid]].astype(np.float32)
            images[name] = img
    return RenderResult(index=index, depth=depth, images=images)


# =============================================================================
# 影像预处理
# =============================================================================
def masked_gaussian(img: np.ndarray, mask: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    m = mask.astype(np.float32)
    x = np.where(mask, img, 0.0).astype(np.float32)
    k = int(2 * math.ceil(3.0 * sigma) + 1)
    num = cv2.GaussianBlur(x, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(m, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)
    return num, den


def local_contrast_normalize(img: np.ndarray, valid: np.ndarray | None = None, sigma: float = 6.0,
                             eps_rel: float = 0.02, min_support: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
    """
    掩膜感知的局部对比度归一化：(x-μ_σ)/sqrt(var_σ + ε)。返回 (lcn, valid_out)，
    无效处为 0。对增益/偏置和低频 BRDF 差异不敏感。
    """
    img = np.asarray(img, dtype=np.float32)
    if valid is None:
        valid = np.isfinite(img)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(img)
    num, den = masked_gaussian(img, valid, sigma)
    mu = num / np.maximum(den, 1e-6)
    d = np.where(valid, img - mu, 0.0).astype(np.float32)
    num2, _ = masked_gaussian(d * d, valid, sigma)
    var = num2 / np.maximum(den, 1e-6)
    ref = float(np.median(var[valid & (den > min_support)])) if np.any(valid & (den > min_support)) else 1.0
    out = d / np.sqrt(var + eps_rel * max(ref, 1e-12))
    ok = valid & (den > min_support)
    out = np.where(ok, np.clip(out, -4.0, 4.0), 0.0).astype(np.float32)
    return out, ok


def resize_to(img: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(np.asarray(img, dtype=np.float32), (int(width), int(height)), interpolation=cv2.INTER_AREA)


def prepare_real_image(full_img: np.ndarray, full_valid: np.ndarray, scale: float,
                       clip_low_pct: float = 0.5, clip_high_pct: float = 99.7) -> Tuple[np.ndarray, np.ndarray]:
    """全分辨率配准波段 → 工作尺度影像（百分位截断抑制泛光/饱和）。"""
    img = np.asarray(full_img, dtype=np.float32)
    valid = np.asarray(full_valid, dtype=bool) & np.isfinite(img)
    if np.any(valid):
        lo, hi = np.percentile(img[valid], [clip_low_pct, clip_high_pct])
        saturated = valid & (img >= hi)
        img = np.clip(img, lo, hi)
        # 泛光/饱和区域标为无效并外扩几个像素，避免其边缘产生伪匹配。
        if np.any(saturated):
            saturated = ndimage.binary_dilation(saturated, iterations=3)
            valid &= ~saturated
    img = np.where(valid, img, 0.0).astype(np.float32)
    H, W = img.shape
    ws = max(1, int(round(W * scale)))
    hs = max(1, int(round(H * scale)))
    if ws == W and hs == H:
        return img, valid
    num = resize_to(img, ws, hs)
    den = resize_to(valid.astype(np.float32), ws, hs)
    out = num / np.maximum(den, 1e-6)
    return out.astype(np.float32), den > 0.95


# =============================================================================
# 分块模板匹配
# =============================================================================
@dataclass
class MatchSet:
    synth_xy: np.ndarray   # (M,2) 工作尺度合成图坐标（模板中心）
    real_xy: np.ndarray    # (M,2) 工作尺度真实影像坐标
    xyz: np.ndarray        # (M,3) 局部坐标
    ncc: np.ndarray        # (M,)
    margin: np.ndarray     # (M,) 主峰-次峰
    point_id: np.ndarray   # (M,) int64 渲染点编号

    @staticmethod
    def empty() -> 'MatchSet':
        return MatchSet(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0), np.zeros(0),
                        np.zeros(0, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.ncc.size)

    def subset(self, mask: np.ndarray) -> 'MatchSet':
        mask = np.asarray(mask)
        return MatchSet(self.synth_xy[mask], self.real_xy[mask], self.xyz[mask], self.ncc[mask],
                        self.margin[mask], self.point_id[mask])


def _subpixel_peak(res: np.ndarray, py: int, px: int) -> Tuple[float, float]:
    h, w = res.shape

    def _parabola(a: float, b: float, c: float) -> float:
        den = a - 2.0 * b + c
        if abs(den) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    dx = _parabola(res[py, px - 1], res[py, px], res[py, px + 1]) if 0 < px < w - 1 else 0.0
    dy = _parabola(res[py - 1, px], res[py, px], res[py + 1, px]) if 0 < py < h - 1 else 0.0
    return px + dx, py + dy


def _xyz_near(xyz_img: np.ndarray, index_img: np.ndarray, cy: int, cx: int, radius: int = 2):
    H, W = index_img.shape
    if index_img[cy, cx] >= 0:
        return xyz_img[cy, cx], int(index_img[cy, cx]), 0.0, 0.0
    best = None
    for r in range(1, radius + 1):
        y0, y1 = max(0, cy - r), min(H, cy + r + 1)
        x0, x1 = max(0, cx - r), min(W, cx + r + 1)
        sub = index_img[y0:y1, x0:x1]
        yy, xx = np.nonzero(sub >= 0)
        if yy.size:
            d2 = (yy + y0 - cy) ** 2 + (xx + x0 - cx) ** 2
            j = int(np.argmin(d2))
            gy, gx = int(yy[j] + y0), int(xx[j] + x0)
            best = (xyz_img[gy, gx], int(index_img[gy, gx]), float(gx - cx), float(gy - cy))
            break
    return best if best is not None else (None, -1, 0.0, 0.0)


def match_patches(synth_lcn: np.ndarray, synth_valid: np.ndarray, real_lcn: np.ndarray, real_valid: np.ndarray,
                  index_img: np.ndarray, points: np.ndarray, patch: int = 48, step: int = 24, search: int = 16,
                  min_valid_frac: float = 0.75, min_real_valid_frac: float = 0.9, min_template_std: float = 0.35,
                  ncc_min: float = 0.3, margin_min: float = 0.03, exclusion_px: int | None = None,
                  predicted_shift: np.ndarray | None = None, depth_img: np.ndarray | None = None,
                  camera: tuple | None = None, edge_depth_m: float | None = None) -> MatchSet:
    """
    在合成图上取模板（规则网格），在真实影像的 ±search 窗口内做 TM_CCOEFF_NORMED。
    predicted_shift: 可选 (2,) 先验平移（真实 = 合成 + shift），用于大偏移时的窗口中心。
    depth_img + camera=(R, C, intr_s)：同名点的三维坐标取“模板中心像元的视线 × z-buffer 深度”
      （精确反投影），而不是该像元上渲染的离散点——后者的真实投影与像元中心相差可达半个像元
      （溅射填充处更大），在粗尺度上会引入与匹配无关的量化误差。
    edge_depth_m：模板中心 3×3 邻域深度跨度超过该值（+1% 距离）时视为深度边缘，舍弃该匹配。
    """
    H, W = synth_lcn.shape
    half = int(patch) // 2
    patch = 2 * half
    search = int(search)
    excl = int(exclusion_px) if exclusion_px is not None else max(2, patch // 8)
    shift = np.zeros(2) if predicted_shift is None else np.asarray(predicted_shift, dtype=np.float64)
    sx_i, sy_i = int(round(shift[0])), int(round(shift[1]))
    s_xy, r_xy, xyz_l, ncc_l, mar_l, pid_l = [], [], [], [], [], []
    valid_f = synth_valid.astype(np.float32)
    real_valid_f = real_valid.astype(np.float32)
    xyz_img = _PointsImage(points, index_img)
    # 用积分图快速统计模板/搜索窗有效比例
    ii_s = cv2.integral(valid_f)
    ii_r = cv2.integral(real_valid_f)

    def _frac(ii, y0, x0, y1, x1):
        return (ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / float(max(1, (y1 - y0) * (x1 - x0)))

    for cy in range(half, H - half, int(step)):
        for cx in range(half, W - half, int(step)):
            ty0, ty1, tx0, tx1 = cy - half, cy + half, cx - half, cx + half
            if _frac(ii_s, ty0, tx0, ty1, tx1) < min_valid_frac:
                continue
            tmpl = synth_lcn[ty0:ty1, tx0:tx1]
            if float(tmpl.std()) < min_template_std:
                continue
            ry0 = ty0 - search + sy_i
            ry1 = ty1 + search + sy_i
            rx0 = tx0 - search + sx_i
            rx1 = tx1 + search + sx_i
            if ry0 < 0 or rx0 < 0 or ry1 > H or rx1 > W:
                continue
            if _frac(ii_r, ry0, rx0, ry1, rx1) < min_real_valid_frac:
                continue
            win = real_lcn[ry0:ry1, rx0:rx1]
            res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
            if not np.all(np.isfinite(res)):
                res = np.nan_to_num(res, nan=-1.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            px, py = int(max_loc[0]), int(max_loc[1])
            if max_val < ncc_min:
                continue
            # 峰值位于搜索窗边缘：真实位移可能超出窗口，放弃
            if px == 0 or py == 0 or px == res.shape[1] - 1 or py == res.shape[0] - 1:
                continue
            masked = res.copy()
            masked[max(0, py - excl):py + excl + 1, max(0, px - excl):px + excl + 1] = -1.0
            second = float(masked.max()) if masked.size else -1.0
            margin = float(max_val) - second
            if margin < margin_min:
                continue
            fx, fy = _subpixel_peak(res, py, px)
            dx = fx - search + sx_i
            dy = fy - search + sy_i
            if depth_img is not None and camera is not None:
                win_d = depth_img[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2]
                fin = np.isfinite(win_d)
                if not fin.any():
                    continue
                zc = float(depth_img[cy, cx]) if np.isfinite(depth_img[cy, cx]) else float(np.median(win_d[fin]))
                if edge_depth_m is not None and float(win_d[fin].max() - win_d[fin].min()) > edge_depth_m + 0.01 * zc:
                    continue
                X = backproject_pixels([cx], [cy], [zc], camera[0], camera[1], camera[2])[0]
                pid = int(index_img[cy, cx])
                ox = oy = 0.0
            else:
                X, pid, ox, oy = _xyz_near(xyz_img, index_img, cy, cx)
            if X is None or not np.all(np.isfinite(X)):
                continue
            s_xy.append((cx + ox, cy + oy))
            r_xy.append((cx + ox + dx, cy + oy + dy))
            xyz_l.append(X)
            ncc_l.append(max_val)
            mar_l.append(margin)
            pid_l.append(pid)
    if not ncc_l:
        return MatchSet.empty()
    return MatchSet(np.asarray(s_xy, dtype=np.float64), np.asarray(r_xy, dtype=np.float64),
                    np.asarray(xyz_l, dtype=np.float64), np.asarray(ncc_l, dtype=np.float64),
                    np.asarray(mar_l, dtype=np.float64), np.asarray(pid_l, dtype=np.int64))


def _integral(a: np.ndarray) -> np.ndarray:
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1, out=ii[1:, 1:])
    return ii


def _box(ii: np.ndarray, y0: np.ndarray, x0: np.ndarray, h: int, w: int) -> np.ndarray:
    return ii[y0 + h, x0 + w] - ii[y0, x0 + w] - ii[y0 + h, x0] + ii[y0, x0]


def match_patches_dense(synth_lcn: np.ndarray, synth_valid: np.ndarray, real_lcn: np.ndarray, real_valid: np.ndarray,
                        index_img: np.ndarray, points: np.ndarray, patch: int = 48, step: int = 24, search: int = 16,
                        min_valid_frac: float = 0.75, min_real_valid_frac: float = 0.9, min_template_std: float = 0.35,
                        ncc_min: float = 0.3, margin_min: float = 0.03, exclusion_px: int | None = None,
                        predicted_shift: np.ndarray | None = None, depth_img: np.ndarray | None = None,
                        camera: tuple | None = None, edge_depth_m: float | None = None) -> MatchSet:
    """
    与 match_patches 结果相同（TM_CCOEFF_NORMED、同样的筛选与亚像素），但对全部模板按位移向量化计算：
    每个位移 d 只做一次整幅乘积 + 积分图，适合小搜索范围、密集网格（纹理阶段、局部位移场）。
    """
    H, W = synth_lcn.shape
    half = int(patch) // 2
    patch = 2 * half
    s = int(search)
    excl = int(exclusion_px) if exclusion_px is not None else max(2, patch // 8)
    shift = np.zeros(2) if predicted_shift is None else np.asarray(predicted_shift, dtype=np.float64)
    sx_i, sy_i = int(round(shift[0])), int(round(shift[1]))
    S = np.asarray(synth_lcn, dtype=np.float64)
    Rl = np.asarray(real_lcn, dtype=np.float64)
    cys, cxs = np.meshgrid(np.arange(half, H - half, int(step)), np.arange(half, W - half, int(step)), indexing='ij')
    cy = cys.ravel()
    cx = cxs.ravel()
    ty0, tx0 = cy - half, cx - half
    ry0, rx0 = ty0 - s + sy_i, tx0 - s + sx_i
    inb = (ry0 >= 0) & (rx0 >= 0) & (ry0 + patch + 2 * s <= H) & (rx0 + patch + 2 * s <= W)
    cy, cx, ty0, tx0, ry0, rx0 = cy[inb], cx[inb], ty0[inb], tx0[inb], ry0[inb], rx0[inb]
    n = float(patch * patch)
    ii_sv = _integral(synth_valid.astype(np.float64))
    ii_rv = _integral(real_valid.astype(np.float64))
    ii_s = _integral(S)
    ii_s2 = _integral(S * S)
    keep = _box(ii_sv, ty0, tx0, patch, patch) / n >= min_valid_frac
    sum_s = _box(ii_s, ty0, tx0, patch, patch)
    var_s = _box(ii_s2, ty0, tx0, patch, patch) - sum_s * sum_s / n
    keep &= np.sqrt(np.maximum(var_s, 0.0) / n) >= min_template_std
    wsz = patch + 2 * s
    keep &= _box(ii_rv, ry0, rx0, wsz, wsz) / float(wsz * wsz) >= min_real_valid_frac
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return MatchSet.empty()
    cy, cx, ty0, tx0, ry0, rx0 = cy[idx], cx[idx], ty0[idx], tx0[idx], ry0[idx], rx0[idx]
    sum_s, var_s = sum_s[idx], var_s[idx]
    ii_r = _integral(Rl)
    ii_r2 = _integral(Rl * Rl)
    K = 2 * s + 1
    ncc = np.full((idx.size, K, K), -1.0)
    for j, ddy in enumerate(range(K)):
        for i, ddx in enumerate(range(K)):
            oy = ddy - s + sy_i
            ox = ddx - s + sx_i
            # P(y, x) = S(y, x) * R(y + oy, x + ox) on the overlapping region
            P = np.zeros_like(S)
            ys0, ys1 = max(0, -oy), min(H, H - oy)
            xs0, xs1 = max(0, -ox), min(W, W - ox)
            P[ys0:ys1, xs0:xs1] = S[ys0:ys1, xs0:xs1] * Rl[ys0 + oy:ys1 + oy, xs0 + ox:xs1 + ox]
            ii_p = _integral(P)
            sp = _box(ii_p, ty0, tx0, patch, patch)
            yr, xr = ty0 + oy, tx0 + ox
            sr = _box(ii_r, yr, xr, patch, patch)
            vr = _box(ii_r2, yr, xr, patch, patch) - sr * sr / n
            num = sp - sum_s * sr / n
            den = np.sqrt(np.maximum(var_s, 0.0) * np.maximum(vr, 0.0))
            ncc[:, j, i] = np.where(den > 1e-12, num / np.maximum(den, 1e-12), -1.0)
    flat = ncc.reshape(idx.size, -1)
    arg = np.argmax(flat, axis=1)
    mx = flat[np.arange(idx.size), arg]
    py, px = arg // K, arg % K
    ok = (mx >= ncc_min) & (px > 0) & (py > 0) & (px < K - 1) & (py < K - 1)
    yy, xx = np.meshgrid(np.arange(K), np.arange(K), indexing='ij')
    outside = (np.abs(yy[None] - py[:, None, None]) > excl) | (np.abs(xx[None] - px[:, None, None]) > excl)
    second = np.where(outside, ncc, -1.0).reshape(idx.size, -1).max(axis=1)
    ok &= (mx - second) >= margin_min
    sel = np.flatnonzero(ok)
    if sel.size == 0:
        return MatchSet.empty()
    r = np.arange(idx.size)[sel]
    pys, pxs = py[sel], px[sel]

    def _par(a, b, c):
        den = a - 2.0 * b + c
        return np.where(np.abs(den) < 1e-12, 0.0, np.clip(0.5 * (a - c) / np.where(np.abs(den) < 1e-12, 1.0, den), -0.5, 0.5))

    c0 = ncc[r, pys, pxs]
    fx = pxs + _par(ncc[r, pys, pxs - 1], c0, ncc[r, pys, pxs + 1])
    fy = pys + _par(ncc[r, pys - 1, pxs], c0, ncc[r, pys + 1, pxs])
    dx = fx - s + sx_i
    dy = fy - s + sy_i
    ccx, ccy = cx[sel], cy[sel]
    if depth_img is not None and camera is not None:
        Hd, Wd = depth_img.shape
        zc = np.full(sel.size, np.nan)
        rng_ = np.zeros(sel.size)
        for k in range(sel.size):
            y, x = int(ccy[k]), int(ccx[k])
            win_d = depth_img[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
            fin = np.isfinite(win_d)
            if not fin.any():
                continue
            zc[k] = depth_img[y, x] if np.isfinite(depth_img[y, x]) else float(np.median(win_d[fin]))
            rng_[k] = float(win_d[fin].max() - win_d[fin].min())
        good = np.isfinite(zc)
        if edge_depth_m is not None:
            good &= rng_ <= float(edge_depth_m) + 0.01 * np.nan_to_num(zc)
        X = np.full((sel.size, 3), np.nan)
        if good.any():
            X[good] = backproject_pixels(ccx[good], ccy[good], zc[good], camera[0], camera[1], camera[2])
        pid = index_img[ccy, ccx].astype(np.int64)
        oxy = np.zeros((sel.size, 2))
    else:
        xyz_img = _PointsImage(points, index_img)
        X = np.full((sel.size, 3), np.nan)
        pid = np.full(sel.size, -1, dtype=np.int64)
        oxy = np.zeros((sel.size, 2))
        for k in range(sel.size):
            Xk, pk, ox, oy = _xyz_near(xyz_img, index_img, int(ccy[k]), int(ccx[k]))
            if Xk is not None:
                X[k], pid[k], oxy[k] = Xk, pk, (ox, oy)
    good = np.all(np.isfinite(X), axis=1)
    sxy = np.column_stack([ccx + oxy[:, 0], ccy + oxy[:, 1]])[good]
    rxy = np.column_stack([ccx + oxy[:, 0] + dx, ccy + oxy[:, 1] + dy])[good]
    return MatchSet(sxy, rxy, X[good], mx[sel][good], (mx[sel] - second[sel])[good], pid[good])


def match_patches_auto(synth_lcn: np.ndarray, *args, **kwargs) -> MatchSet:
    """按计算量在逐模板匹配与按位移向量化匹配之间自动选择（两者结果相同）。"""
    H, W = synth_lcn.shape
    patch = int(kwargs.get('patch', 48))
    step = max(1, int(kwargs.get('step', 24)))
    search = int(kwargs.get('search', 16))
    n_t = max(1, (H - patch) // step + 1) * max(1, (W - patch) // step + 1)
    dense_cost = (2 * search + 1) ** 2 * H * W * 1.4e-8
    loop_cost = n_t * 1.8e-3
    fn = match_patches_dense if dense_cost < loop_cost else match_patches
    return fn(synth_lcn, *args, **kwargs)


# =============================================================================
# 位姿求解
# =============================================================================
class _PointsImage:
    """按需把 index 图映射为 xyz 图（惰性，避免为每个模板重复索引整幅图）。"""

    def __init__(self, points: np.ndarray, index_img: np.ndarray):
        self.points = points
        self.index_img = index_img

    def __getitem__(self, key):
        y, x = key
        i = int(self.index_img[y, x])
        if i < 0:
            return np.array([np.nan, np.nan, np.nan])
        return np.asarray(self.points[i], dtype=np.float64)


def working_to_full(xy: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    out = np.empty_like(xy)
    out[:, 0] = (xy[:, 0] + 0.5) / scale_x - 0.5
    out[:, 1] = (xy[:, 1] + 0.5) / scale_y - 0.5
    return out


@dataclass
class PosePriors:
    position_sigma_m: np.ndarray            # (3,) 东、北、高
    rotation_sigma_deg: float | None = None  # None=旋转不加先验
    pixel_sigma_px: float = 1.0              # 观测噪声尺度（全分辨率像素）


def _scene_residuals(params: np.ndarray, X: np.ndarray, uv: np.ndarray, w: np.ndarray, R0: np.ndarray,
                     C_prior: np.ndarray, intr: CameraIntrinsics, priors: PosePriors,
                     fix_position: bool) -> np.ndarray:
    omega = params[:3]
    C = C_prior + (0.0 if fix_position else params[3:6])
    R = rotation_left_update(R0, omega)
    u, v, z = project_points(X, R, C, intr)
    bad = ~np.isfinite(u) | ~np.isfinite(v)
    ru = np.where(bad, 1e3, u - uv[:, 0]) * w / priors.pixel_sigma_px
    rv = np.where(bad, 1e3, v - uv[:, 1]) * w / priors.pixel_sigma_px
    res = [ru, rv]
    if not fix_position:
        res.append(params[3:6] / np.asarray(priors.position_sigma_m, dtype=np.float64))
    if priors.rotation_sigma_deg is not None:
        res.append(omega / math.radians(float(priors.rotation_sigma_deg)))
    return np.concatenate(res)


def solve_scene_pose(X: np.ndarray, uv_full: np.ndarray, weights: np.ndarray, R0: np.ndarray, C_prior: np.ndarray,
                     C_start: np.ndarray, intr: CameraIntrinsics, priors: PosePriors, loss: str = 'soft_l1',
                     f_scale: float = 1.5, fix_position: bool = False, max_nfev: int = 200):
    """
    单景稳健后方交会。参数 = [ω(3), ΔC(3)]，C = C_prior + ΔC，R = exp(ω)·R0。
    C_start 用于初值（ΔC0 = C_start - C_prior）。
    返回 (R, C, residual_px (M,2), success)。
    """
    X = np.asarray(X, dtype=np.float64)
    uv = np.asarray(uv_full, dtype=np.float64)
    w = np.sqrt(np.clip(np.asarray(weights, dtype=np.float64), 1e-3, None))
    x0 = np.zeros(3 if fix_position else 6, dtype=np.float64)
    if not fix_position:
        x0[3:6] = np.asarray(C_start, dtype=np.float64) - np.asarray(C_prior, dtype=np.float64)
    sol = least_squares(
        _scene_residuals, x0, loss=loss, f_scale=float(f_scale), method='trf', x_scale='jac',
        args=(X, uv, w, np.asarray(R0, dtype=np.float64), np.asarray(C_prior, dtype=np.float64), intr, priors, fix_position),
        max_nfev=int(max_nfev),
    )
    omega = sol.x[:3]
    C = np.asarray(C_prior, dtype=np.float64) + (0.0 if fix_position else sol.x[3:6])
    R = rotation_left_update(R0, omega)
    u, v, _ = project_points(X, R, C, intr)
    resid = np.column_stack([u - uv[:, 0], v - uv[:, 1]])
    return R, C, resid, bool(sol.success)


def robust_pose_with_outliers(X: np.ndarray, uv_full: np.ndarray, weights: np.ndarray, R_init: np.ndarray,
                              C_init: np.ndarray, C_prior: np.ndarray, intr: CameraIntrinsics, priors: PosePriors,
                              gross_px: float, final_min_px: float, fix_position: bool = False,
                              min_inliers: int = 12) -> dict:
    """
    三段式稳健解算：
      1) 以 Cauchy 核、较大尺度（gross_px）解算，剔除粗差；
      2) 由 MAD 自适应阈值 max(3σ, final_min_px) 选内点；
      3) 内点上以 soft-L1 核精化。
    """
    n = int(np.asarray(X).shape[0])
    out = {'R': np.asarray(R_init, dtype=np.float64), 'C': np.asarray(C_init, dtype=np.float64),
           'inliers': np.zeros(n, dtype=bool), 'residual_px': np.full((n, 2), np.nan),
           'success': False, 'n_matches': n, 'n_inliers': 0, 'rmse_px': np.nan, 'median_px': np.nan}
    if n < min_inliers:
        return out
    # 先只解旋转（位置固定在当前值），稳定初值
    R1, _, _, _ = solve_scene_pose(X, uv_full, weights, R_init, C_init, C_init, intr, priors,
                                   loss='cauchy', f_scale=max(2.0, gross_px / 3.0), fix_position=True)
    R2, C2, res, _ = solve_scene_pose(X, uv_full, weights, R1, C_prior, C_init, intr, priors,
                                      loss='cauchy', f_scale=max(2.0, gross_px / 3.0), fix_position=fix_position)
    err = np.hypot(res[:, 0], res[:, 1])
    keep = np.isfinite(err) & (err < gross_px)
    if int(keep.sum()) < min_inliers:
        return out
    med = float(np.median(err[keep]))
    mad = float(np.median(np.abs(err[keep] - med))) * 1.4826
    thr = max(float(final_min_px), med + 3.0 * max(mad, 1e-6))
    inl = np.isfinite(err) & (err < thr)
    if int(inl.sum()) < min_inliers:
        return out
    R3, C3, _, ok = solve_scene_pose(X[inl], uv_full[inl], weights[inl], R2, C_prior, C2, intr, priors,
                                     loss='soft_l1', f_scale=1.0, fix_position=fix_position)
    u, v, _ = project_points(X, R3, C3, intr)
    res_all = np.column_stack([u - uv_full[:, 0], v - uv_full[:, 1]])
    err_all = np.hypot(res_all[:, 0], res_all[:, 1])
    inl = np.isfinite(err_all) & (err_all < thr)
    e_in = err_all[inl]
    out.update({
        'R': R3, 'C': C3, 'inliers': inl, 'residual_px': res_all, 'success': bool(ok),
        'n_inliers': int(inl.sum()), 'threshold_px': float(thr),
        'rmse_px': float(np.sqrt(np.mean(e_in ** 2))) if e_in.size else np.nan,
        'median_px': float(np.median(e_in)) if e_in.size else np.nan,
    })
    return out


# =============================================================================
# 多景联合平差（共享内参 + GNSS 系统偏差）
# =============================================================================
@dataclass
class JointOptions:
    estimate_focal: bool = True
    estimate_k1: bool = True
    estimate_k2: bool = False
    estimate_principal_point: bool = False
    estimate_common_offset: bool = True
    estimate_gnss_rotation: bool = True
    gnss_rotation_sigma_deg: float = 10.0
    focal_sigma_rel: float = 0.05
    k1_sigma: float = 0.1
    k2_sigma: float = 0.1
    pp_sigma_px: float = 30.0
    common_offset_sigma_m: np.ndarray = field(default_factory=lambda: np.array([20.0, 20.0, 50.0]))
    position_sigma_m: np.ndarray = field(default_factory=lambda: np.array([3.0, 3.0, 5.0]))
    rotation_sigma_deg: float | None = None
    pixel_sigma_px: float = 1.0
    loss: str = 'soft_l1'
    f_scale: float = 1.0
    max_nfev: int = 60


@dataclass
class SceneObs:
    scene_id: str
    R0: np.ndarray        # 初值旋转
    C_gnss: np.ndarray    # GNSS 位置（局部坐标）
    X: np.ndarray         # (M,3)
    uv: np.ndarray        # (M,2) 全分辨率观测
    w: np.ndarray         # (M,)
    C0: np.ndarray | None = None  # 初值位置（默认 C_gnss + b0）


def _global_layout(opts: JointOptions) -> List[str]:
    names = []
    if opts.estimate_common_offset:
        names += ['bx', 'by', 'bz']
    if opts.estimate_gnss_rotation:
        names += ['theta_z']
    if opts.estimate_focal:
        names += ['log_f']
    if opts.estimate_k1:
        names += ['k1']
    if opts.estimate_k2:
        names += ['k2']
    if opts.estimate_principal_point:
        names += ['dcx', 'dcy']
    return names


def rotate_about_z(C: np.ndarray, theta_rad: float) -> np.ndarray:
    """绕局部原点（半球中心）的铅垂轴旋转 GNSS 位置：GNSS 坐标系与点云坐标系之间的水平旋转。"""
    c, s_ = math.cos(float(theta_rad)), math.sin(float(theta_rad))
    C = np.asarray(C, dtype=np.float64)
    return np.array([c * C[0] - s_ * C[1], s_ * C[0] + c * C[1], C[2]], dtype=np.float64)


def gnss_to_local(C_gnss: np.ndarray, b: np.ndarray, theta_rad: float = 0.0) -> np.ndarray:
    """GNSS 位置 → 点云坐标系中的相机位置先验：Rz(θ)·C + b。"""
    return rotate_about_z(C_gnss, theta_rad) + np.asarray(b, dtype=np.float64)


def _unpack_globals(g: np.ndarray, names: List[str], intr0: CameraIntrinsics, b0: np.ndarray,
                    theta0: float = 0.0):
    d = dict(zip(names, g))
    b = np.array([d.get('bx', b0[0]), d.get('by', b0[1]), d.get('bz', b0[2])], dtype=np.float64)
    theta = float(d.get('theta_z', theta0))
    intr = intr0.with_updates(
        focal_scale=math.exp(float(d.get('log_f', 0.0))),
        k1=float(d['k1']) if 'k1' in d else None,
        k2=float(d['k2']) if 'k2' in d else None,
        dcx=float(d.get('dcx', 0.0)),
        dcy=float(d.get('dcy', 0.0)),
    )
    return b, intr, theta


def joint_adjust(scenes: List[SceneObs], intr0: CameraIntrinsics, opts: JointOptions,
                 b0: np.ndarray | None = None, intr_nominal: CameraIntrinsics | None = None,
                 theta0: float = 0.0, verbose: bool = False) -> dict:
    """
    结构固定的多景联合平差：
      参数：每景 [ω_k(3), δ_k(3)]，全局 [b(3), θ_z, log f, k1, (k2), (Δcx, Δcy)]
      C_k = Rz(θ_z)·C_k^GNSS + b + δ_k；R_k = exp(ω_k) R0_k
      （θ_z：GNSS 坐标系与点云坐标系之间绕铅垂轴的旋转，局部原点为半球中心）
      残差：重投影 / σ_px；先验 δ_k/σ_pos，b/σ_b，log(f/f_nom)/σ_f，k/σ_k，(c-c_nom)/σ_c
    intr0 为本次迭代的初值内参；先验始终相对 intr_nominal（标称 FOV、影像中心）。
    """
    K = len(scenes)
    nominal = intr0 if intr_nominal is None else intr_nominal
    logf_offset = math.log(intr0.fx / nominal.fx)
    cx_offset = intr0.cx - nominal.cx
    cy_offset = intr0.cy - nominal.cy
    b0 = np.zeros(3) if b0 is None else np.asarray(b0, dtype=np.float64)
    gnames = _global_layout(opts)
    G = len(gnames)
    g0 = np.zeros(G, dtype=np.float64)
    for i, nm in enumerate(gnames):
        if nm in ('bx', 'by', 'bz'):
            g0[i] = b0['xyz'.index(nm[1])]
        elif nm == 'theta_z':
            g0[i] = float(theta0)
        elif nm == 'k1':
            g0[i] = intr0.k1
        elif nm == 'k2':
            g0[i] = intr0.k2
    x0 = np.zeros(6 * K + G, dtype=np.float64)
    for k, sc in enumerate(scenes):
        if sc.C0 is not None:
            x0[6 * k + 3:6 * k + 6] = np.asarray(sc.C0) - gnss_to_local(sc.C_gnss, b0, theta0)
    x0[6 * K:] = g0
    # 若 b 不估计，则固定为 b0；k1/k2 不估计则沿用 intr0
    intr_base = replace(intr0, k1=intr0.k1 if not opts.estimate_k1 else 0.0,
                        k2=intr0.k2 if not opts.estimate_k2 else 0.0)

    counts = [int(sc.X.shape[0]) for sc in scenes]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    M = int(offsets[-1])
    pos_sig = np.asarray(opts.position_sigma_m, dtype=np.float64)
    b_sig = np.asarray(opts.common_offset_sigma_m, dtype=np.float64)
    n_prior_scene = 3 + (3 if opts.rotation_sigma_deg is not None else 0)
    n_prior_global = G
    n_res = 2 * M + K * n_prior_scene + n_prior_global

    sqrt_w = [np.sqrt(np.clip(sc.w, 1e-3, None)) for sc in scenes]

    def fun(x: np.ndarray) -> np.ndarray:
        g = x[6 * K:]
        b, intr, th = _unpack_globals(g, gnames, intr_base, b0, theta0)
        out = np.empty(n_res, dtype=np.float64)
        for k, sc in enumerate(scenes):
            om = x[6 * k:6 * k + 3]
            dl = x[6 * k + 3:6 * k + 6]
            R = rotation_left_update(sc.R0, om)
            C = gnss_to_local(sc.C_gnss, b, th) + dl
            u, v, _ = project_points(sc.X, R, C, intr)
            ru = np.where(np.isfinite(u), u - sc.uv[:, 0], 1e3) * sqrt_w[k] / opts.pixel_sigma_px
            rv = np.where(np.isfinite(v), v - sc.uv[:, 1], 1e3) * sqrt_w[k] / opts.pixel_sigma_px
            a, bnd = offsets[k], offsets[k + 1]
            out[2 * a:2 * bnd:2] = ru
            out[2 * a + 1:2 * bnd:2] = rv
        p = 2 * M
        for k in range(K):
            out[p:p + 3] = x[6 * k + 3:6 * k + 6] / pos_sig
            p += 3
            if opts.rotation_sigma_deg is not None:
                out[p:p + 3] = x[6 * k:6 * k + 3] / math.radians(float(opts.rotation_sigma_deg))
                p += 3
        for i, nm in enumerate(gnames):
            val = g[i]
            if nm in ('bx', 'by', 'bz'):
                out[p] = val / b_sig['xyz'.index(nm[1])]
            elif nm == 'theta_z':
                out[p] = val / math.radians(float(opts.gnss_rotation_sigma_deg))
            elif nm == 'log_f':
                out[p] = (val + logf_offset) / float(opts.focal_sigma_rel)
            elif nm == 'k1':
                out[p] = val / float(opts.k1_sigma)
            elif nm == 'k2':
                out[p] = val / float(opts.k2_sigma)
            elif nm == 'dcx':
                out[p] = (val + cx_offset) / float(opts.pp_sigma_px)
            else:
                out[p] = (val + cy_offset) / float(opts.pp_sigma_px)
            p += 1
        return out

    # 稀疏雅可比结构（COO 直接构造，避免 lil 逐元素赋值过慢）
    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    for k in range(K):
        a, bnd = offsets[k], offsets[k + 1]
        rows = np.arange(2 * a, 2 * bnd, dtype=np.int64)
        cols = np.r_[np.arange(6 * k, 6 * k + 6), np.arange(6 * K, 6 * K + G)].astype(np.int64)
        rows_l.append(np.repeat(rows, cols.size))
        cols_l.append(np.tile(cols, rows.size))
    p = 2 * M
    for k in range(K):
        rows_l.append(np.arange(p, p + 3, dtype=np.int64))
        cols_l.append(np.arange(6 * k + 3, 6 * k + 6, dtype=np.int64))
        p += 3
        if opts.rotation_sigma_deg is not None:
            rows_l.append(np.arange(p, p + 3, dtype=np.int64))
            cols_l.append(np.arange(6 * k, 6 * k + 3, dtype=np.int64))
            p += 3
    if G:
        rows_l.append(np.arange(p, p + G, dtype=np.int64))
        cols_l.append(np.arange(6 * K, 6 * K + G, dtype=np.int64))
    rr = np.concatenate(rows_l)
    cc = np.concatenate(cols_l)
    J = coo_matrix((np.ones(rr.size, dtype=np.int8), (rr, cc)), shape=(n_res, 6 * K + G)).tocsr()

    sol = least_squares(fun, x0, jac_sparsity=J, loss=opts.loss, f_scale=float(opts.f_scale),
                        method='trf', x_scale='jac', max_nfev=int(opts.max_nfev), verbose=2 if verbose else 0)
    x = sol.x
    b, intr, th = _unpack_globals(x[6 * K:], gnames, intr_base, b0, theta0)
    results = []
    for k, sc in enumerate(scenes):
        om = x[6 * k:6 * k + 3]
        dl = x[6 * k + 3:6 * k + 6]
        R = rotation_left_update(sc.R0, om)
        C = gnss_to_local(sc.C_gnss, b, th) + dl
        u, v, _ = project_points(sc.X, R, C, intr)
        res = np.column_stack([u - sc.uv[:, 0], v - sc.uv[:, 1]])
        results.append({'scene_id': sc.scene_id, 'R': R, 'C': C, 'delta_m': dl.copy(), 'residual_px': res})
    return {'scenes': results, 'common_offset_m': b, 'gnss_rotation_rad': th, 'intrinsics': intr,
            'success': bool(sol.success),
            'cost': float(sol.cost), 'nfev': int(sol.nfev), 'global_names': gnames,
            'global_values': x[6 * K:].tolist()}


# =============================================================================
# 纹理（多视角中位数）
# =============================================================================
def robust_group_median(point_ids: np.ndarray, values: np.ndarray, n_points: int,
                        min_views: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对 (点编号, 值) 列表按点求中位数与 MAD。返回 (median, mad, count)，
    观测数 < min_views 的点为 NaN。
    """
    pid = np.asarray(point_ids, dtype=np.int32 if n_points < 2**31 - 1 else np.int64)
    val = np.asarray(values, dtype=np.float32)
    ok = np.isfinite(val) & (pid >= 0)
    pid = pid[ok]
    val = val[ok]
    med = np.full(n_points, np.nan, dtype=np.float32)
    mad = np.full(n_points, np.nan, dtype=np.float32)
    cnt = np.zeros(n_points, dtype=np.int32)
    if pid.size == 0:
        return med, mad, cnt
    order = np.lexsort((val, pid))
    pid_s = pid[order]
    val_s = val[order]
    starts = np.flatnonzero(np.r_[True, pid_s[1:] != pid_s[:-1]])
    counts = np.diff(np.r_[starts, pid_s.size])
    ids = pid_s[starts]
    cnt[ids] = counts
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    m = 0.5 * (val_s[lo] + val_s[hi])
    good = counts >= int(min_views)
    med[ids[good]] = m[good]
    # MAD：|v - median| 的中位数
    rep = np.repeat(m, counts)
    dev = np.abs(val_s - rep)
    order2 = np.lexsort((dev, np.repeat(np.arange(ids.size), counts)))
    dev_s = dev[order2]
    md = 0.5 * (dev_s[lo] + dev_s[hi])
    mad[ids[good]] = md[good]
    return med, mad, cnt


# =============================================================================
# 质检图
# =============================================================================
def to_uint8(img: np.ndarray, valid: np.ndarray | None = None, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if valid is None:
        valid = np.isfinite(img)
    out = np.zeros(img.shape, dtype=np.uint8)
    if not np.any(valid):
        return out
    lo, hi = np.percentile(img[valid], [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1e-6
    out[valid] = np.clip((img[valid] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return out


# =============================================================================
# 粗搜索（大初始误差时的全局定位）
# =============================================================================
def masked_ncc_map(S: np.ndarray, S_ok: np.ndarray, T: np.ndarray, T_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    掩膜归一化互相关（Padfield 2012 思路）：对每个平移只在“画布有效 ∩ 模板有效”的重叠区上计算 NCC。
    返回 (ncc, overlap_frac)，overlap_frac = 重叠像元数 / 模板有效像元数。
    避免普通 TM_CCOEFF_NORMED 在画布空白区（点云覆盖范围外）产生的伪峰。
    """
    Sm = np.asarray(S_ok, dtype=np.float32)
    Tm = np.asarray(T_ok, dtype=np.float32)
    S0 = np.where(S_ok, S, 0.0).astype(np.float32)
    T0 = np.where(T_ok, T, 0.0).astype(np.float32)
    mt = cv2.TM_CCORR
    n = cv2.matchTemplate(Sm, Tm, mt).astype(np.float64)
    sS = cv2.matchTemplate(S0, Tm, mt).astype(np.float64)
    sSS = cv2.matchTemplate(S0 * S0, Tm, mt).astype(np.float64)
    sT = cv2.matchTemplate(Sm, T0, mt).astype(np.float64)
    sTT = cv2.matchTemplate(Sm, T0 * T0, mt).astype(np.float64)
    sST = cv2.matchTemplate(S0, T0, mt).astype(np.float64)
    nn = np.maximum(n, 1.0)
    cov = sST - sS * sT / nn
    vS = sSS - sS * sS / nn
    vT = sTT - sT * sT / nn
    den = np.sqrt(np.maximum(vS, 0.0) * np.maximum(vT, 0.0))
    ncc = np.where(den > 1e-9 * np.maximum(nn, 1.0), cov / np.maximum(den, 1e-12), 0.0)
    frac = n / max(float(Tm.sum()), 1.0)
    return np.clip(ncc, -1.0, 1.0), frac


def coarse_global_search(points: np.ndarray, attr: np.ndarray, R: np.ndarray, C: np.ndarray,
                         intr_full: CameraIntrinsics, real_img_s: np.ndarray, real_valid_s: np.ndarray,
                         scale: float, pad_fraction: float = 0.5, roll_range_deg: float = 6.0,
                         roll_step_deg: float = 1.0, lcn_sigma: float = 3.0, crop_fraction: float = 0.8,
                         splat_px: int = 1, grid_step: int = 8, top_k: int = 3,
                         min_sep_deg: float = 4.0, min_sep_px: float = 6.0,
                         min_overlap: float = 0.3, peaks_per_angle: int = 3) -> dict:
    """
    在扩大视场的合成画布上搜索真实影像（绕光轴旋转 ± roll_range，模板匹配）。
    相关度用掩膜 NCC（只在点云有渲染的重叠区计算），得分 = NCC × sqrt(重叠比例)，
    近似于相关峰的显著性（z 值），既不偏向小重叠的伪峰，也不要求影像全部被点云覆盖（大倾角影像）。
    结构图与真实影像是不同模态，粗尺度相关峰可能偏弱，因此返回前 top_k 个相互分离的
    候选（旋转角或位置不同），由调用方逐一精化验证后择优。
    每个候选附带 2D–3D 伪同名点（真实像素 ↔ 画布渲染点），用于只解旋转的位姿更新。
      real_img_s/real_valid_s：工作尺度（scale）的真实影像
    """
    intr_s = intr_full.scaled(scale)
    padx = int(round(pad_fraction * intr_s.width))
    pady = int(round(pad_fraction * intr_s.height))
    canvas = replace(intr_s, width=intr_s.width + 2 * padx, height=intr_s.height + 2 * pady,
                     cx=intr_s.cx + padx, cy=intr_s.cy + pady)
    rr = render_points(points, R, C, canvas, attrs={'a': attr}, splat_px=splat_px)
    S = rr.images['a']
    S_lcn, S_ok = local_contrast_normalize(S, np.isfinite(S), lcn_sigma)
    R_lcn, R_ok = local_contrast_normalize(real_img_s, real_valid_s, lcn_sigma)
    h, w = R_lcn.shape
    ch, cw = int(h * crop_fraction), int(w * crop_fraction)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    center = ((w - 1) * 0.5, (h - 1) * 0.5)
    angles = np.arange(-float(roll_range_deg), float(roll_range_deg) + 1e-9, float(roll_step_deg))
    if angles.size == 0:
        angles = np.array([0.0])
    R_okf = R_ok.astype(np.float32)
    peaks = []  # (score, theta, px, py, M, ncc, overlap)
    identity_score = np.nan
    excl = max(3, int(min_sep_px))
    for theta in angles:
        M = cv2.getRotationMatrix2D(center, float(theta), 1.0)
        rot = cv2.warpAffine(R_lcn, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        rot_ok = cv2.warpAffine(R_okf, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.99
        tmpl = rot[y0:y0 + ch, x0:x0 + cw]
        tmpl_ok = rot_ok[y0:y0 + ch, x0:x0 + cw]
        if int(tmpl_ok.sum()) < 100:
            continue
        ncc, frac = masked_ncc_map(S_lcn, S_ok, tmpl, tmpl_ok)
        res = np.where(frac >= float(min_overlap), ncc * np.sqrt(np.clip(frac, 0.0, 1.0)), -1.0)
        res = np.nan_to_num(res, nan=-1.0).astype(np.float32)
        if abs(theta) < 1e-9:
            iy, ix = pady + y0, padx + x0
            if 0 <= iy < res.shape[0] and 0 <= ix < res.shape[1]:
                identity_score = float(res[iy, ix])
        # 每个角度取若干空间上分离的峰
        work = res.copy()
        for _ in range(int(peaks_per_angle)):
            _, mx, _, loc = cv2.minMaxLoc(work)
            if mx <= -0.5:
                break
            px, py = loc
            fx, fy = _subpixel_peak(res, py, px)
            peaks.append((float(mx), float(theta), fx, fy, M, float(ncc[py, px]), float(frac[py, px])))
            work[max(0, py - excl):py + excl + 1, max(0, px - excl):px + excl + 1] = -1.0
    peaks.sort(key=lambda t: -t[0])
    out = {'identity_score': identity_score, 'best_score': peaks[0][0] if peaks else np.nan,
           'roll_deg': peaks[0][1] if peaks else 0.0, 'candidates': []}
    sx = intr_s.width / float(intr_full.width)
    sy = intr_s.height / float(intr_full.height)
    ys, xs = np.mgrid[y0:y0 + ch:grid_step, x0:x0 + cw:grid_step]
    xs = xs.reshape(-1).astype(np.float64)
    ys = ys.reshape(-1).astype(np.float64)
    chosen = []
    for pk in peaks:
        if len(chosen) >= int(top_k):
            break
        if not all(abs(pk[1] - c[1]) >= min_sep_deg or math.hypot(pk[2] - c[2], pk[3] - c[3]) >= min_sep_px
                   for c in chosen):
            continue
        score, theta, px, py, M, ncc_v, frac_v = pk
        Minv = cv2.invertAffineTransform(M)  # 旋转图坐标 → 原图坐标
        # 旋转图中模板左上角 (x0, y0) 对应画布 (px, py)
        cx_c = xs - x0 + px
        cy_c = ys - y0 + py
        ok = (cx_c >= 0) & (cy_c >= 0) & (cx_c <= canvas.width - 1) & (cy_c <= canvas.height - 1)
        ix = np.clip(np.rint(cx_c).astype(np.int64), 0, canvas.width - 1)
        iy = np.clip(np.rint(cy_c).astype(np.int64), 0, canvas.height - 1)
        idx = rr.index[iy, ix]
        ok &= (idx >= 0) & S_ok[iy, ix]
        orig_x = Minv[0, 0] * xs + Minv[0, 1] * ys + Minv[0, 2]
        orig_y = Minv[1, 0] * xs + Minv[1, 1] * ys + Minv[1, 2]
        ok &= (orig_x >= 0) & (orig_y >= 0) & (orig_x <= w - 1) & (orig_y <= h - 1)
        ok &= R_ok[np.clip(np.rint(orig_y).astype(np.int64), 0, h - 1),
                   np.clip(np.rint(orig_x).astype(np.int64), 0, w - 1)]
        if int(ok.sum()) < 12:
            continue
        chosen.append(pk)
        uv_work = np.column_stack([orig_x[ok], orig_y[ok]])
        out['candidates'].append({
            'score': score, 'roll_deg': theta, 'ncc': ncc_v, 'overlap': frac_v,
            'shift_px_working': (float(px - (padx + x0)), float(py - (pady + y0))),
            'uv_full': working_to_full(uv_work, sx, sy),
            'xyz': np.asarray(points[idx[ok]], dtype=np.float64),
        })
    return out


# =============================================================================
# 局部形变场（非刚性残差：树冠晃动、LiDAR 与影像采集时刻的差异等）
# =============================================================================
def smooth_displacement_field(uv: np.ndarray, res: np.ndarray, weights: np.ndarray, sigma_px: float,
                              width: int, height: int, grid_px: int = 16, shrink: float = 0.1,
                              robust_px: float = 3.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    由密集匹配残差（真实像点 − 刚性投影，全分辨率像素）估计平滑的局部位移场 D(u, v)。
    高斯归一化卷积（格网 grid_px，平滑尺度 sigma_px）；支撑弱的区域向 0 收缩（shrink × 支撑中位数）；
    两遍稳健估计：第二遍剔除偏离第一遍位移场超过 robust_px 的匹配。
    返回 (fx, fy, support)，均为 (gh, gw) 格网，格点 k 对应像素 k*grid_px。
    """
    uv = np.asarray(uv, dtype=np.float64)
    res = np.asarray(res, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    gh, gw = int(height) // int(grid_px) + 1, int(width) // int(grid_px) + 1
    s = float(sigma_px) / float(grid_px)

    def _fit(mask):
        acc = np.zeros((3, gh, gw))
        gi = np.clip(np.rint(uv[mask, 1] / grid_px).astype(int), 0, gh - 1)
        gj = np.clip(np.rint(uv[mask, 0] / grid_px).astype(int), 0, gw - 1)
        np.add.at(acc[0], (gi, gj), w[mask] * res[mask, 0])
        np.add.at(acc[1], (gi, gj), w[mask] * res[mask, 1])
        np.add.at(acc[2], (gi, gj), w[mask])
        num_x = ndimage.gaussian_filter(acc[0], s, mode='constant')
        num_y = ndimage.gaussian_filter(acc[1], s, mode='constant')
        den = ndimage.gaussian_filter(acc[2], s, mode='constant')
        pos = den[den > 0]
        lam = float(shrink) * (float(np.median(pos)) if pos.size else 1.0)
        return num_x / (den + lam), num_y / (den + lam), den

    keep = np.all(np.isfinite(res), axis=1) & np.isfinite(w) & (w > 0)
    if int(keep.sum()) < 10:
        z = np.zeros((gh, gw), np.float32)
        return z, z.copy(), z.copy()
    fx, fy, den = _fit(keep)
    pred = sample_displacement_field(fx, fy, uv, grid_px)
    dev = np.hypot(res[:, 0] - pred[:, 0], res[:, 1] - pred[:, 1])
    keep2 = keep & (dev <= float(robust_px))
    if int(keep2.sum()) >= 10:
        fx, fy, den = _fit(keep2)
    return fx.astype(np.float32), fy.astype(np.float32), den.astype(np.float32)


def sample_displacement_field(fx: np.ndarray, fy: np.ndarray, uv: np.ndarray, grid_px: int = 16) -> np.ndarray:
    """在像素位置 uv (N,2) 处双线性插值位移场，返回 (N,2)。"""
    uv = np.asarray(uv, dtype=np.float64)
    coords = [uv[:, 1] / float(grid_px), uv[:, 0] / float(grid_px)]
    return np.column_stack([ndimage.map_coordinates(np.asarray(fx, np.float64), coords, order=1, mode='nearest'),
                            ndimage.map_coordinates(np.asarray(fy, np.float64), coords, order=1, mode='nearest')])


def warp_to_view(img_j: np.ndarray, valid_j: np.ndarray, depth_i: np.ndarray, depth_j: np.ndarray,
                 cam_i: tuple, cam_j: tuple, field_i: tuple | None = None, field_j: tuple | None = None,
                 vis_tol: tuple = (0.3, 0.003)) -> Tuple[np.ndarray, np.ndarray]:
    """
    经由点云表面（视图 i 的 z-buffer 深度）把影像 j 重采样到视图 i 的像素格网。
    cam_* = (R, C, intr)；field_* = (fx, fy, grid_px) 局部位移场（真实像点 = 投影 + D）。
    返回 (warped_j, valid)。
    """
    R_i, C_i, I_i = cam_i
    R_j, C_j, I_j = cam_j
    H, W = depth_i.shape
    vv, uu = np.mgrid[0:H, 0:W]
    pu = uu.reshape(-1).astype(np.float64)
    pv = vv.reshape(-1).astype(np.float64)
    if field_i is not None:  # 视图 i 的像元 p 显示的是刚性投影位于 q ≈ p − D_i(p) 的表面点
        d = sample_displacement_field(field_i[0], field_i[1], np.column_stack([pu, pv]), field_i[2])
        pu = pu - d[:, 0]
        pv = pv - d[:, 1]
    qi = np.clip(np.rint(pv).astype(np.int64), 0, H - 1)
    qj = np.clip(np.rint(pu).astype(np.int64), 0, W - 1)
    dq = depth_i[qi, qj]
    ok = np.isfinite(dq)
    X = backproject_pixels(pu[ok], pv[ok], dq[ok], R_i, C_i, I_i)
    uj, vj, zj = project_points(X, R_j, C_j, I_j)
    inb = np.isfinite(uj) & (uj >= 0) & (vj >= 0) & (uj <= W - 1) & (vj <= H - 1)
    iu = np.clip(np.rint(np.nan_to_num(uj)).astype(np.int64), 0, W - 1)
    iv = np.clip(np.rint(np.nan_to_num(vj)).astype(np.int64), 0, H - 1)
    dz = depth_j[iv, iu]
    vis = inb & np.isfinite(dz) & (zj <= dz + float(vis_tol[0]) + float(vis_tol[1]) * zj)
    if field_j is not None:
        d = sample_displacement_field(field_j[0], field_j[1], np.column_stack([np.nan_to_num(uj), np.nan_to_num(vj)]),
                                      field_j[2])
        uj = uj + d[:, 0]
        vj = vj + d[:, 1]
    mapx = np.full(H * W, -1.0, np.float32)
    mapy = np.full(H * W, -1.0, np.float32)
    mapx[ok] = np.where(vis, uj, -1.0)
    mapy[ok] = np.where(vis, vj, -1.0)
    mapx = mapx.reshape(H, W)
    mapy = mapy.reshape(H, W)
    warped = cv2.remap(np.asarray(img_j, np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
    valid = np.zeros(H * W, bool)
    valid[ok] = vis
    valid = valid.reshape(H, W)
    valid &= cv2.remap(np.asarray(valid_j, np.float32), mapx, mapy, cv2.INTER_NEAREST, borderValue=0) > 0.5
    return warped, valid


def pairwise_misalignment(img_i: np.ndarray, valid_i: np.ndarray, warped_j: np.ndarray, valid_wj: np.ndarray,
                          depth_i: np.ndarray, grid_step: int = 48, patch: int = 48, search: int = 5,
                          ncc_min: float = 0.5, lcn_sigma: float = 6.0, edge_m: float = 2.0) -> np.ndarray:
    """
    同一传感器两景之间的独立一致性检验：把 warp 到视图 i 的影像 j 与影像 i 做分块匹配，
    匹配位移即两景在该处的相对配准误差（视图 i 像素）。返回 (N,5)：u, v, dx, dy, ncc。
    """
    okd = np.isfinite(depth_i)
    d_hi = np.where(okd, depth_i, -1e9).astype(np.float32)
    d_lo = np.where(okd, depth_i, 1e9).astype(np.float32)
    k = np.ones((5, 5), np.uint8)
    edge = (cv2.dilate(d_hi, k) - cv2.erode(d_lo, k)) > float(edge_m)
    a_lcn, a_ok = local_contrast_normalize(img_i, valid_i, lcn_sigma)
    b_lcn, b_ok = local_contrast_normalize(warped_j, valid_wj & ~edge, lcn_sigma)
    H, W = a_lcn.shape
    half = int(patch) // 2
    s = int(search)
    out = []
    for cy in range(half + s, H - half - s, int(grid_step)):
        for cx in range(half + s, W - half - s, int(grid_step)):
            t = b_lcn[cy - half:cy + half, cx - half:cx + half]
            tm = b_ok[cy - half:cy + half, cx - half:cx + half]
            if tm.mean() < 0.6 or float(t[tm].std()) < 0.35:
                continue
            win = a_lcn[cy - half - s:cy + half + s, cx - half - s:cx + half + s]
            wm = a_ok[cy - half - s:cy + half + s, cx - half - s:cx + half + s]
            if wm.mean() < 0.95:
                continue
            res, frac = masked_ncc_map(win, wm, t, tm)
            res = np.where(frac > 0.9, res, -1.0).astype(np.float32)
            _, mx, _, loc = cv2.minMaxLoc(res)
            px, py = loc
            if mx < ncc_min or px in (0, res.shape[1] - 1) or py in (0, res.shape[0] - 1):
                continue
            fx_, fy_ = _subpixel_peak(res, py, px)
            out.append((cx, cy, fx_ - s, fy_ - s, mx))
    return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 5))


def global_ncc(a: np.ndarray, a_ok: np.ndarray, b: np.ndarray, b_ok: np.ndarray) -> float:
    m = np.asarray(a_ok, dtype=bool) & np.asarray(b_ok, dtype=bool)
    if int(m.sum()) < 100:
        return float('nan')
    x = a[m].astype(np.float64)
    y = b[m].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else float('nan')
