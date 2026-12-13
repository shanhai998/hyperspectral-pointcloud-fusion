# -*- coding: utf-8 -*-
"""
hdrf.physics —— 观测几何、光照与大气的解析量（全部与光谱观测无关，可用于留一视角预测）
====================================================================================

1. 观测几何
   v：单元 → 相机的单位向量；s：目标 → 太阳的单位向量（格网坐标）。
   观测天顶角 θv = arccos(v_z)；相位角 g = arccos(v·s)（太阳—目标—传感器夹角，g = 0 为热点方向）。

2. 阴影隐藏（热点）函数（Hapke 1986；Kuusk 1991 的同类形式）
   H(g; h) = 1 / (1 + tan(g/2) / h)，h 为热点宽度参数（无量纲，约等于“阴影尺度/遮挡物尺度”）。
   用来描述足迹内 LiDAR 无法分辨的细小遮挡（针叶、小枝、叶簇内部）随相位角的“阴影被隐藏”效应。

3. 晴空辐照度（Bird & Riordan 1986 式的简化光谱模型，只用于计算各景之间的相对变化）
   大气质量 m = 1 / (cosθs + 0.50572 (96.07995 − θs)^−1.6364)（Kasten & Young 1989）；
   瑞利光学厚度 τR(λ)（Bodhaine et al. 1999，按地面气压缩放）；气溶胶 τa(λ) = τ550 (λ/550)^−α；
   直射 E_dir = cosθs · exp(−(τR + τa) m)；
   漫射 E_dif ≈ cosθs · [0.5 (1 − exp(−τR m)) exp(−τa m) + F_a ω_a (1 − exp(−τa m)) exp(−0.5 τR m)]；
   总辐照度 E = E_dir + E_dif（相对大气层顶光谱辐照度）。
   白板定标在航拍开始时进行（全部场景共用一组白板），场景 k 的观测反射率需乘以
   N_k(λ) = E(λ, θs,ref) / E(λ, θs,k) 才是相对同一时刻光照的 HDRF（本数据 19 min 内太阳天顶角 23.5° → 27.8°，N 约 1.00 → 1.04）。

4. 传感器—冠层之间的大气（审稿人 3）
   该气层（冠层顶 → 无人机，约 100–160 m）的垂直光学厚度 τ_l(λ) = τR(λ) Δz/H_R + τa(λ) Δz/H_a
   （H_R = 8.4 km，H_a 为气溶胶标高，默认 1.5 km）。沿视线的透过率 T_v = exp(−τ_l / μv)；
   单次散射程辐射（反射率因子单位）ρ_path ≈ (E_dir,n / E) · [τR,l P_R(Θ) + ω_a τa,l P_HG(Θ)] / (4 μv)，
   Θ = 180° − g 为散射角，P_R = 0.75(1 + cos²Θ)，P_HG 为 Henyey–Greenstein（g_HG = 0.7）。
   校正：ρ_toc = (ρ_obs − ρ_path) / T_v。程辐射同时用数据中最暗（深阴影）单元的反射率给出经验上限。

5. RTLSR 核（Ross-Thick / Li-Sparse-Reciprocal，Lucht et al. 2000）只用于对照基线（B2/B3），不进入最终模型。
"""
from __future__ import annotations

import numpy as np


# =============================================================================
# 几何
# =============================================================================
def phase_angle_deg(cos_phase: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(cos_phase, -1.0, 1.0)))


def shadow_hiding(cos_phase: np.ndarray, width: float = 0.3) -> np.ndarray:
    """H(g; h) = 1/(1 + tan(g/2)/h)。g = 0 时为 1，随相位角增大单调减小。"""
    g = np.arccos(np.clip(np.asarray(cos_phase, dtype=np.float64), -1.0, 1.0))
    return 1.0 / (1.0 + np.tan(0.5 * g) / float(width))


def rtlsr_kernels(sza_deg, vza_deg, raa_deg, br: float = 1.0, hb: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Ross-Thick 与 Li-Sparse-Reciprocal 核（Lucht et al. 2000）。raa 为太阳与传感器方位角之差。"""
    ti = np.radians(np.asarray(sza_deg, dtype=np.float64))
    tv = np.radians(np.asarray(vza_deg, dtype=np.float64))
    phi = np.radians(np.asarray(raa_deg, dtype=np.float64))
    cxi = np.cos(ti) * np.cos(tv) + np.sin(ti) * np.sin(tv) * np.cos(phi)
    xi = np.arccos(np.clip(cxi, -1, 1))
    kvol = ((np.pi / 2 - xi) * np.cos(xi) + np.sin(xi)) / (np.cos(ti) + np.cos(tv)) - np.pi / 4
    ti_ = np.arctan(br * np.tan(ti))
    tv_ = np.arctan(br * np.tan(tv))
    cxi_ = np.cos(ti_) * np.cos(tv_) + np.sin(ti_) * np.sin(tv_) * np.cos(phi)
    D = np.sqrt(np.maximum(np.tan(ti_) ** 2 + np.tan(tv_) ** 2 - 2 * np.tan(ti_) * np.tan(tv_) * np.cos(phi), 0))
    sec = 1 / np.cos(ti_) + 1 / np.cos(tv_)
    cost = hb * np.sqrt(D ** 2 + (np.tan(ti_) * np.tan(tv_) * np.sin(phi)) ** 2) / sec
    t = np.arccos(np.clip(cost, -1, 1))
    O = (t - np.sin(t) * np.cos(t)) * sec / np.pi
    kgeo = O - sec + 0.5 * (1 + cxi_) / np.cos(ti_) / np.cos(tv_)
    return kvol, kgeo


# =============================================================================
# 大气与辐照度
# =============================================================================
def rayleigh_tau(wl_nm, pressure_hpa: float = 1000.0) -> np.ndarray:
    """Bodhaine et al. (1999) 瑞利光学厚度（海平面标准大气按气压缩放）。"""
    lam = np.asarray(wl_nm, dtype=np.float64) / 1000.0
    lam2 = lam * lam
    tau = 0.0021520 * (1.0455996 - 341.29061 / lam2 - 0.90230850 * lam2) / (1.0 + 0.0027059889 / lam2 - 85.968563 * lam2)
    return tau * float(pressure_hpa) / 1013.25


def aerosol_tau(wl_nm, aod550: float = 0.3, angstrom: float = 1.3) -> np.ndarray:
    return float(aod550) * (np.asarray(wl_nm, dtype=np.float64) / 550.0) ** (-float(angstrom))


def air_mass(sza_deg) -> np.ndarray:
    z = np.asarray(sza_deg, dtype=np.float64)
    return 1.0 / (np.cos(np.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364)


def clear_sky_irradiance(wl_nm, sza_deg, aod550: float = 0.3, angstrom: float = 1.3, pressure_hpa: float = 1000.0,
                         ssa: float = 0.9, forward_fraction: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """返回 (E_dir_horizontal, E_dif)，单位为大气层顶光谱辐照度。广播 wl 与 sza。"""
    wl = np.asarray(wl_nm, dtype=np.float64)
    mu = np.cos(np.radians(np.asarray(sza_deg, dtype=np.float64)))
    m = air_mass(sza_deg)
    tr = rayleigh_tau(wl, pressure_hpa)
    ta = aerosol_tau(wl, aod550, angstrom)
    Tr = np.exp(-tr * m)
    Ta = np.exp(-ta * m)
    e_dir = mu * Tr * Ta
    e_dif = mu * (0.5 * (1 - Tr) * Ta + forward_fraction * ssa * (1 - Ta) * np.exp(-0.5 * tr * m))
    return e_dir, e_dif


def irradiance_factor(wl_nm, sza_deg, sza_ref_deg, **kw) -> np.ndarray:
    """N(λ, θs) = E(λ, θs,ref) / E(λ, θs)：把各景反射率换到参考时刻光照下。"""
    d0, f0 = clear_sky_irradiance(wl_nm, sza_ref_deg, **kw)
    d1, f1 = clear_sky_irradiance(wl_nm, sza_deg, **kw)
    return (d0 + f0) / (d1 + f1)


def hg_phase(cos_theta, g: float = 0.7) -> np.ndarray:
    c = np.asarray(cos_theta, dtype=np.float64)
    return (1 - g * g) / (1 + g * g - 2 * g * c) ** 1.5


def path_terms(wl_nm, sza_deg, mu_v, cos_phase, dz_m, aod550: float = 0.3, angstrom: float = 1.3,
               aerosol_scale_height_km: float = 1.5, pressure_hpa: float = 1000.0, ssa: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """
    冠层—传感器气层的 (T_v, ρ_path)。dz_m 为气层厚度（传感器高度 − 目标高度），mu_v = cosθv。
    Θ（散射角，入射光传播方向与出射方向的夹角）满足 cosΘ = −cos g。
    """
    wl = np.asarray(wl_nm, dtype=np.float64)
    dz = np.asarray(dz_m, dtype=np.float64)
    tr_l = rayleigh_tau(wl, pressure_hpa) * dz / 8434.0
    ta_l = aerosol_tau(wl, aod550, angstrom) * dz / (1000.0 * float(aerosol_scale_height_km))
    mv = np.clip(np.asarray(mu_v, dtype=np.float64), 0.2, 1.0)
    T = np.exp(-(tr_l + ta_l) / mv)
    cos_scat = -np.asarray(cos_phase, dtype=np.float64)
    pr = 0.75 * (1 + cos_scat ** 2)
    pa = hg_phase(cos_scat, 0.7)
    e_dir, e_dif = clear_sky_irradiance(wl, sza_deg, aod550, angstrom, pressure_hpa, ssa)
    mu_s = np.cos(np.radians(np.asarray(sza_deg, dtype=np.float64)))
    e_dir_n = e_dir / np.maximum(mu_s, 1e-6)
    rho = e_dir_n / (e_dir + e_dif) * (tr_l * pr + ssa * ta_l * pa) / (4.0 * mv)
    return T, rho
