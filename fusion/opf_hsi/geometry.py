# -*- coding: utf-8 -*-
"""
opf_hsi.geometry —— 初始相机姿态与坐标变换（01 步使用）。

BRDF 观测角度约定（本工程数据）：
    VAA（观测方位角）：相机“看向”的水平方向（sensor → target 方位，north_cw）
    VZA（观测天顶角）：相机光轴与铅垂向下方向（nadir）的夹角
因此相机光轴 forward 由 (VAA, VZA) 直接构造：zenith_reference=from_nadir、
observation_is_target_to_sensor=false、camera_forward_is_opposite_observation=false，
得到 forward.z < 0（俯视相机）。相机坐标系为 OpenCV 约定（x 右、y 下、z 前）。
这些只是 02 步自动配准的初值，02 步会估计逐景姿态、GNSS 系统偏差与相机内参。
"""
import math
from typing import Dict, Tuple

import numpy as np
from pyproj import Transformer


def rotation_matrix_axis(axis: np.ndarray, deg: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = axis / n
    a = math.radians(float(deg))
    c = math.cos(a)
    s = math.sin(a)
    C = 1.0 - c
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ], dtype=np.float64)


def build_observation_direction_vector(azimuth_deg: float, zenith_deg: float, azimuth_reference: str = 'north_cw', zenith_reference: str = 'from_nadir') -> np.ndarray:
    """
    根据 (azimuth_deg, zenith_deg) 构造单位观测向量。

    azimuth_reference:
      - 'north_cw'  : 方位角从正北为 0，顺时针为正
      - 'east_ccw'  : 方位角从正东为 0，逆时针为正
    zenith_reference:
      - 'from_up' / 'from_zenith'  : 天顶角自正上方起算（0°=正上方，90°=水平）
      - 'from_down' / 'from_nadir' : 天顶角自正下方起算（0°=正下方，90°=水平）
    """
    az_ref = str(azimuth_reference).lower().strip()
    ze_ref = str(zenith_reference).lower().strip()
    az = math.radians(float(azimuth_deg))
    ze = math.radians(float(zenith_deg))
    if ze_ref in {'from_up', 'from_zenith'}:
        ze_from_up = ze
    elif ze_ref in {'from_down', 'from_nadir'}:
        ze_from_up = math.pi - ze
    else:
        raise ValueError(f'暂不支持的 zenith_reference: {zenith_reference}')
    if az_ref == 'north_cw':
        vec = np.array([
            math.sin(ze_from_up) * math.sin(az),
            math.sin(ze_from_up) * math.cos(az),
            math.cos(ze_from_up),
        ], dtype=np.float64)
    elif az_ref == 'east_ccw':
        vec = np.array([
            math.sin(ze_from_up) * math.cos(az),
            math.sin(ze_from_up) * math.sin(az),
            math.cos(ze_from_up),
        ], dtype=np.float64)
    else:
        raise ValueError(f'暂不支持的 azimuth_reference: {azimuth_reference}')
    n = float(np.linalg.norm(vec))
    if n <= 1e-12:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return vec / n


def build_camera_forward_vector(azimuth_deg: float, zenith_deg: float, angle_cfg: Dict) -> np.ndarray:
    """
    由 BRDF (azimuth, zenith) 构造相机前向（光轴指向 target）的单位向量。

    配置含义：
      - observation_is_target_to_sensor=true  : obs 表示“目标→传感器”方向（标准 BRDF 语义）
      - observation_is_target_to_sensor=false : obs 表示“传感器→目标”方向（即相机朝向本身）
      - camera_forward_is_opposite_observation=true : forward = -obs
      - camera_forward_is_opposite_observation=false: forward =  obs

    本工程默认：obs 即为 sensor→target（forward=obs），但必须将 zenith_reference 配
    为 `from_nadir`，这样 obs.z = -cos(VZA) < 0（正常俯视），anchor/投影才能正确。
    """
    obs = build_observation_direction_vector(
        azimuth_deg=azimuth_deg,
        zenith_deg=zenith_deg,
        azimuth_reference=str(angle_cfg.get('azimuth_reference', 'north_cw')),
        zenith_reference=str(angle_cfg.get('zenith_reference', 'from_nadir')),
    )
    observation_is_target_to_sensor = bool(angle_cfg.get('observation_is_target_to_sensor', False))
    camera_forward_is_opposite_observation = bool(angle_cfg.get('camera_forward_is_opposite_observation', False))
    forward = obs.copy()
    # target→sensor 时需要取反；sensor→target 时不取反。
    if observation_is_target_to_sensor and camera_forward_is_opposite_observation:
        forward = -obs
    elif (not observation_is_target_to_sensor) and camera_forward_is_opposite_observation:
        forward = -obs
    n = float(np.linalg.norm(forward))
    if n <= 1e-12:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return forward / n


def build_camera_frame(forward: np.ndarray, world_up: np.ndarray | None = None, roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = np.asarray(forward, dtype=np.float64)
    forward /= max(1e-12, float(np.linalg.norm(forward)))
    if world_up is None:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        world_up = np.asarray(world_up, dtype=np.float64)
        world_up /= max(1e-12, float(np.linalg.norm(world_up)))
    right = np.cross(forward, world_up)
    nr = float(np.linalg.norm(right))
    if nr <= 1e-12:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback, forward))) > 0.95:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, fallback)
        nr = float(np.linalg.norm(right))
    right /= max(1e-12, nr)
    down = np.cross(forward, right)
    down /= max(1e-12, float(np.linalg.norm(down)))
    if abs(float(roll_deg)) > 1e-9:
        Rr = rotation_matrix_axis(forward, roll_deg)
        right = Rr @ right
        down = Rr @ down
    return right, down, forward


def build_world_to_camera_matrix(right: np.ndarray, down: np.ndarray, forward: np.ndarray) -> np.ndarray:
    return np.vstack([
        np.asarray(right, dtype=np.float64),
        np.asarray(down, dtype=np.float64),
        np.asarray(forward, dtype=np.float64),
    ])


def make_transformer(src_crs: str, dst_crs: str) -> Transformer:
    return Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def apply_post_ops(x: np.ndarray, y: np.ndarray, ops: Dict) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).copy()
    y = np.asarray(y, dtype=np.float64).copy()
    if ops.get('swap_xy', False):
        x, y = y, x
    if ops.get('subtract_x_zone_prefix_million') is not None:
        x -= float(ops['subtract_x_zone_prefix_million']) * 1e6
    if ops.get('subtract_y_zone_prefix_million') is not None:
        y -= float(ops['subtract_y_zone_prefix_million']) * 1e6
    x += float(ops.get('x_offset_m', 0.0) or 0.0)
    y += float(ops.get('y_offset_m', 0.0) or 0.0)
    return x, y


def transform_lonlat_to_projected(lon, lat, src_crs: str, dst_crs: str, ops: Dict) -> Tuple[np.ndarray, np.ndarray]:
    transformer = make_transformer(src_crs, dst_crs)
    x, y = transformer.transform(lon, lat)
    return apply_post_ops(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), ops)


def compute_view_residual_deg(cam_xyz: np.ndarray, target_xyz: np.ndarray, view_azimuth_deg: np.ndarray, view_zenith_deg: np.ndarray, angle_cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    把“从 (cam, target) 几何推算出的方位/天顶角”与 Excel 中给出的
    view_azimuth_deg / view_zenith_deg 比较，用于 CRS 候选粗评分和质检。

    自适应以下两种观测约定：
      - target→sensor（标准 BRDF）：obs_vec = cam - target
      - sensor→target（本工程数据）：obs_vec = target - cam
    """
    if bool(angle_cfg.get('observation_is_target_to_sensor', False)):
        obs_vec = np.asarray(cam_xyz, dtype=np.float64) - np.asarray(target_xyz, dtype=np.float64)
    else:
        obs_vec = np.asarray(target_xyz, dtype=np.float64) - np.asarray(cam_xyz, dtype=np.float64)
    dist = np.linalg.norm(obs_vec, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        if str(angle_cfg.get('azimuth_reference', 'north_cw')).lower().strip() == 'north_cw':
            pred_az = np.degrees(np.arctan2(obs_vec[:, 0], obs_vec[:, 1]))
        else:
            pred_az = np.degrees(np.arctan2(obs_vec[:, 1], obs_vec[:, 0]))
        pred_az = np.mod(pred_az, 360.0)
        # pred_zenith_from_up 是 obs_vec 与 +z 轴的夹角
        pred_zenith = np.degrees(np.arccos(np.clip(obs_vec[:, 2] / np.maximum(dist, 1e-12), -1.0, 1.0)))
        if str(angle_cfg.get('zenith_reference', 'from_nadir')).lower().strip() in {'from_down', 'from_nadir'}:
            pred_zenith = 180.0 - pred_zenith
    az_res = np.abs(((pred_az - view_azimuth_deg + 180.0) % 360.0) - 180.0)
    ze_res = np.abs(pred_zenith - view_zenith_deg)
    return az_res, ze_res
