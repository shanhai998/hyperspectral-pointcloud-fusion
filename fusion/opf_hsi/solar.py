# -*- coding: utf-8 -*-
"""
opf_hsi.solar — 太阳几何（NOAA 近似公式），自 v3 步骤 02 抽出为库函数。

GPS 时间默认按本地时区（Asia/Shanghai）解释；方位角以正北为 0、顺时针为正；
太阳向量为“目标 → 太阳”，坐标轴 x=东、y=北、z=天顶。
"""
from datetime import timedelta, timezone

try:
    from zoneinfo import ZoneInfo
except ModuleNotFoundError:  # pragma: no cover
    ZoneInfo = None

import numpy as np
import pandas as pd


def _resolve_timezone(tz_name: str):
    name = str(tz_name or 'Asia/Shanghai').strip() or 'Asia/Shanghai'
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:
            pass

    normalized = name.lower().replace('_', '/')
    if normalized in {'utc', 'z', 'gmt'}:
        return timezone.utc
    if normalized in {'asia/shanghai', 'asia/chongqing', 'asia/harbin', 'asia/beijing', 'prc', 'cst', 'china'}:
        return timezone(timedelta(hours=8), name='Asia/Shanghai')
    return timezone(timedelta(hours=8), name='Asia/Shanghai')


def _parse_time(value, tz_name: str, assume_naive_local: bool = True):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    text = str(value).strip()
    if not text or text.lower() in {'nan', 'nat', 'none'}:
        return pd.NaT
    # pandas handles camera timestamps, Excel datetimes and ISO strings.
    ts = pd.to_datetime(text, errors='coerce')
    if pd.isna(ts):
        return pd.NaT
    tz = _resolve_timezone(tz_name)
    if ts.tzinfo is None:
        if assume_naive_local:
            ts = ts.tz_localize(tz)
        else:
            ts = ts.tz_localize(timezone.utc)
    else:
        ts = ts.tz_convert(tz)
    return ts


def _julian_day_from_utc(ts_utc: pd.Timestamp) -> float:
    # Unix epoch -> Julian day.
    return float(ts_utc.timestamp() / 86400.0 + 2440587.5)


def _solar_position_noaa(dt_local: pd.Timestamp, lat_deg: float, lon_deg: float):
    """NOAA-style solar position approximation.

    Returns solar zenith/elevation/azimuth in degrees. Azimuth is north=0,
    clockwise positive, matching the project camera azimuth convention.
    """
    if pd.isna(dt_local) or not np.isfinite(lat_deg) or not np.isfinite(lon_deg):
        return np.nan, np.nan, np.nan

    dt_utc = dt_local.tz_convert(timezone.utc)
    jd = _julian_day_from_utc(dt_utc)
    T = (jd - 2451545.0) / 36525.0

    L0 = (280.46646 + T * (36000.76983 + 0.0003032 * T)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)

    Mrad = np.deg2rad(M)
    C = (
        np.sin(Mrad) * (1.914602 - T * (0.004817 + 0.000014 * T))
        + np.sin(2.0 * Mrad) * (0.019993 - 0.000101 * T)
        + np.sin(3.0 * Mrad) * 0.000289
    )
    true_long = L0 + C
    omega = 125.04 - 1934.136 * T
    lambda_app = true_long - 0.00569 - 0.00478 * np.sin(np.deg2rad(omega))

    eps0 = 23.0 + (26.0 + ((21.448 - T * (46.815 + T * (0.00059 - T * 0.001813)))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * np.cos(np.deg2rad(omega))

    eps_rad = np.deg2rad(eps)
    lam_rad = np.deg2rad(lambda_app)
    decl_rad = np.arcsin(np.sin(eps_rad) * np.sin(lam_rad))

    y = np.tan(eps_rad / 2.0) ** 2
    L0_rad = np.deg2rad(L0)
    eq_time = 4.0 * np.rad2deg(
        y * np.sin(2.0 * L0_rad)
        - 2.0 * e * np.sin(Mrad)
        + 4.0 * e * y * np.sin(Mrad) * np.cos(2.0 * L0_rad)
        - 0.5 * y * y * np.sin(4.0 * L0_rad)
        - 1.25 * e * e * np.sin(2.0 * Mrad)
    )  # minutes

    # Work from UTC minutes. True solar time = UTC clock minutes + eqtime + 4*longitude.
    utc = dt_utc.to_pydatetime()
    minutes_utc = utc.hour * 60.0 + utc.minute + utc.second / 60.0 + utc.microsecond / 60000000.0
    true_solar_time = (minutes_utc + eq_time + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = true_solar_time / 4.0 - 180.0
    if hour_angle_deg < -180.0:
        hour_angle_deg += 360.0

    lat_rad = np.deg2rad(lat_deg)
    ha_rad = np.deg2rad(hour_angle_deg)
    cos_zen = (
        np.sin(lat_rad) * np.sin(decl_rad)
        + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(ha_rad)
    )
    cos_zen = np.clip(cos_zen, -1.0, 1.0)
    zenith_deg = float(np.rad2deg(np.arccos(cos_zen)))
    elevation_deg = 90.0 - zenith_deg

    # NOAA azimuth: degrees clockwise from north.
    az_rad = np.arctan2(
        np.sin(ha_rad),
        np.cos(ha_rad) * np.sin(lat_rad) - np.tan(decl_rad) * np.cos(lat_rad),
    )
    azimuth_deg = (float(np.rad2deg(az_rad)) + 180.0) % 360.0
    return zenith_deg, elevation_deg, azimuth_deg


def _sun_vector_from_zenith_azimuth(zenith_deg: float, azimuth_deg: float):
    if not np.isfinite(zenith_deg) or not np.isfinite(azimuth_deg):
        return np.nan, np.nan, np.nan
    th = np.deg2rad(zenith_deg)
    ph = np.deg2rad(azimuth_deg)
    # ENU-like project axes: x=east, y=north, z=up.
    sx = np.sin(th) * np.sin(ph)
    sy = np.sin(th) * np.cos(ph)
    sz = np.cos(th)
    return float(sx), float(sy), float(sz)


def solar_geometry(time_value, lat_deg: float, lon_deg: float, tz_name: str = 'Asia/Shanghai',
                   assume_naive_local: bool = True) -> dict:
    """返回 {datetime_local_iso, solar_zenith_deg, solar_azimuth_deg, sun_dir_xyz, valid}。"""
    ts = _parse_time(time_value, tz_name=tz_name, assume_naive_local=assume_naive_local)
    if pd.isna(ts):
        return {'datetime_local_iso': '', 'solar_zenith_deg': float('nan'), 'solar_azimuth_deg': float('nan'),
                'sun_dir_xyz': [float('nan')] * 3, 'valid': False}
    zen, _elev, az = _solar_position_noaa(ts, float(lat_deg), float(lon_deg))
    sx, sy, sz = _sun_vector_from_zenith_azimuth(zen, az)
    return {'datetime_local_iso': ts.isoformat(), 'solar_zenith_deg': float(zen), 'solar_azimuth_deg': float(az),
            'sun_dir_xyz': [sx, sy, sz], 'valid': bool(np.isfinite(zen) and np.isfinite(az))}
