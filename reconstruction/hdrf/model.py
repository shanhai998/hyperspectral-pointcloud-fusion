# -*- coding: utf-8 -*-
"""PDR: shared directional geometry and robust same-point residual reconstruction.

Public configurations are view_mean, geometry_response, and PDR. The final
selector resolves to PDR. Each fit excludes the held-out scene from shared
coefficients, point levels and local residual histories. Historical numerical
helpers below remain unchanged so frozen experiment identities remain valid.
"""
from __future__ import annotations
import time
from copy import deepcopy
import numpy as np
from .physics import irradiance_factor, path_terms, rtlsr_kernels, shadow_hiding

G_KNOTS = [0.0, 2.0, 5.0, 10.0, 20.0, 35.0, 60.0, 100.0, 180.0]
V_KNOTS = [0.0, 15.0, 30.0, 45.0, 60.0, 90.0]
G_GEOMETRY = [f'gspl{j}' for j in range(len(G_KNOTS)-1)] + [f'vspl{j}' for j in range(len(V_KNOTS)-1)] + ['off_axis']
SPLINE_RIDGE = 1e-3
AR_FINAL = {'method': 'kriging', 'cov': 'm32', 'theta0_deg': 20.0, 'nugget': 0.3, 'm_nearest': 16,
            'robust_level': 1.5, 'robust': 2.0}
MODEL_SPECS = {
    'view_mean': {'terms': [], 'irradiance': False, 'desc': 'View-mean baseline: quality-weighted same-point training mean'},
    'geometry_response': {'terms': list(G_GEOMETRY), 'irradiance': False, 'ridge_rel': SPLINE_RIDGE,
                          'desc': 'Geometry response: fourteen shared directional terms'},
    'PDR': {'terms': list(G_GEOMETRY), 'irradiance': False, 'ridge_rel': SPLINE_RIDGE,
            'angular_residual': dict(AR_FINAL), 'global_model': 'geometry_response',
            'desc': 'PDR: fourteen shared geometry terms and robust same-point directional residuals'},
}
FINAL_MODEL = 'PDR'

def get_spec(name: str) -> dict:
    if name in ('final', '', None):
        name = FINAL_MODEL
    if name not in MODEL_SPECS:
        raise KeyError(f'Unknown public configuration {name}; choose {list(MODEL_SPECS)}. Archived experiments use hdrf.history.model_specs explicitly.')
    s = deepcopy(MODEL_SPECS[name])
    s.setdefault('form', 'linear')
    s.setdefault('strata', None)
    s.setdefault('modifiers', [])
    s.setdefault('hot_width', 0.3)
    s['name'] = name
    return s

# =============================================================================
# 预测变量与单元调节变量
# =============================================================================
def unit_strata(units: dict, kind: str | None) -> np.ndarray | None:
    if not kind:
        return None
    if kind == 'illumination':
        s = units['sun_visibility']
        return np.where(s >= 0.7, 2, np.where(s >= 0.1, 1, 0)).astype(np.int8)
    raise ValueError(f'未知分层 {kind}')


def term_values(cols: dict, term: str, sza: np.ndarray, saa: np.ndarray, hot_width: float) -> np.ndarray:
    n = np.asarray(cols['k']).shape[0]
    if term in ('cos_vn', 'cos_v_top') and term not in cols:      # 没有法向时为常数（不起作用）
        return np.full(n, 0.5)
    if term in ('f_sun', 'svf_fp', 'p_back', 'p_fore', 'mu_v', 'cos_phase', 'cos_vn', 'cos_v_top', 'cos_v_gnd'):
        if term not in cols:
            return np.zeros(n)
        return np.asarray(cols[term], dtype=np.float64)
    if term in ('f_sun_ctx', 'f_sun_small', 'f_sun_mid'):
        for key in (term, 'f_sun'):
            if key in cols:
                return np.asarray(cols[key], dtype=np.float64)
    if term == 'hot':
        return shadow_hiding(cols['cos_phase'], hot_width)
    if term == 'hot_w':
        return shadow_hiding(cols['cos_phase'], 1.0)
    if term == 'hot_n':
        return shadow_hiding(cols['cos_phase'], 0.1)
    if term.startswith('gspl') or term.startswith('vspl'):
        j = int(term[4:])
        if term.startswith('gspl'):
            x = np.degrees(np.arccos(np.clip(np.asarray(cols['cos_phase'], dtype=np.float64), -1.0, 1.0)))
            kn = G_KNOTS
        else:
            x = np.degrees(np.arccos(np.clip(np.asarray(cols['mu_v'], dtype=np.float64), -1.0, 1.0)))
            kn = V_KNOTS
        return hat_basis(x, kn, j)
    if term == 'off_axis':
        if 'off_axis_deg' not in cols:
            return np.zeros(n)
        return (np.asarray(cols['off_axis_deg'], dtype=np.float64) / 20.0) ** 2
    if term == 'air':
        return 1.0 / np.clip(np.asarray(cols['mu_v'], dtype=np.float64), 0.2, 1.0)
    if term in ('kvol', 'kgeo'):
        kv, kg = rtlsr_kernels(sza[cols['k']], cols['vza'], cols['raa'])
        return kv if term == 'kvol' else kg
    raise KeyError(term)


def hat_basis(x: np.ndarray, knots: list, j: int) -> np.ndarray:
    """分段线性基函数：在节点 j 处为 1，在相邻节点处为 0（端点外侧取常数）。"""
    kn = np.asarray(knots, dtype=np.float64)
    x = np.clip(np.asarray(x, dtype=np.float64), kn[0], kn[-1])
    out = np.zeros_like(x)
    if j > 0:
        m = (x >= kn[j - 1]) & (x <= kn[j])
        out[m] = (x[m] - kn[j - 1]) / (kn[j] - kn[j - 1])
    if j < kn.size - 1:
        m = (x >= kn[j]) & (x <= kn[j + 1])
        out[m] = np.maximum(out[m], (kn[j + 1] - x[m]) / (kn[j + 1] - kn[j]))
    return out


def design(cols: dict, spec: dict, units: dict, sza: np.ndarray, saa: np.ndarray) -> np.ndarray:
    """观测级预测变量 X (N, q)（不含分层/变系数展开；展开由 modifiers 在单元层面完成）。"""
    terms = spec['terms']
    if not terms:
        return np.zeros((np.asarray(cols['k']).size, 0))
    return np.column_stack([term_values(cols, t, sza, saa, spec['hot_width']) for t in terms])


def _rank_unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    out = np.zeros(v.size)
    if fin.sum() > 1:
        order = np.argsort(v[fin], kind='mergesort')
        r = np.empty(order.size)
        r[order] = np.arange(order.size)
        out[fin] = 2.0 * (r + 0.5) / order.size - 1.0
    return out


def modifier_values(units: dict, name: str) -> np.ndarray:
    if name == 'sunvis':
        v = units['sun_visibility']
    elif name == 'svf':
        v = units['sky_view_factor']
    elif name == 'depth':
        v = np.log1p(np.maximum(units['depth_below_canopy_m'], 0))
    elif name == 'hag':
        v = units['height_above_ground_m']
    elif name == 'conf':
        v = units.get('normal_conf', np.zeros(units['n_points'].size))
    elif name == 'intensity':
        v = units.get('intensity', np.zeros(units['n_points'].size))
    elif name == 'top_nz':
        v = units.get('top_nz', np.ones(units['n_points'].size))
    else:
        raise KeyError(name)
    return _rank_unit(v)


def modifiers(units: dict, spec: dict) -> np.ndarray:
    """单元调节变量 Z (nU, A)：光照类别 one-hot（或常数 1）+ 连续结构属性（秩变换到 (−1,1)）。"""
    nU = int(units['n_points'].size)
    st = unit_strata(units, spec.get('strata'))
    cols = []
    if st is None:
        cols.append(np.ones(nU))
    else:
        cols += [(st == j).astype(np.float64) for j in range(3)]
    for m in spec.get('modifiers') or []:
        cols.append(modifier_values(units, m))
    return np.column_stack(cols)


def modifier_names(spec: dict) -> list[str]:
    base = ['shaded', 'partial', 'sunlit'] if spec.get('strata') else ['all']
    return base + list(spec.get('modifiers') or [])


def irr_factors(data, spec: dict, atm: dict | None = None) -> np.ndarray:
    """(N, B) 乘到观测上的因子（辐照度归一化）；不用时为 None。"""
    sza = data.meta['_sza']
    wl = np.asarray(data.wavelengths)
    if not spec.get('irradiance'):
        return None
    f = irradiance_factor(wl[None, :], sza[:, None], reference_sza(sza), **(atm or {}))   # (K, B)
    return f[data['k']]


def reference_sza(sza: np.ndarray) -> float:
    """辐照度归一化与虚拟视角使用的参考太阳天顶角：各景太阳天顶角的中位数（本数据约 14:14 的太阳位置）。"""
    return float(np.median(np.asarray(sza, dtype=np.float64)))


# =============================================================================
# 充分统计量（每个单元 q×q）
# =============================================================================
class UnitStats:
    """逐单元的加权和；Y 为 (N,B)，X 为 (N,q)。"""

    def __init__(self, unit: np.ndarray, nU: int, w: np.ndarray, X: np.ndarray, Y: np.ndarray):
        self.nU = nU
        q = X.shape[1]
        B = Y.shape[1]
        self.p, self.B = q, B
        u = unit
        self.Sw = np.bincount(u, w, nU)
        self.Sx = np.stack([np.bincount(u, w * X[:, a], nU) for a in range(q)], 1) if q else np.zeros((nU, 0))
        self.Sxx = np.zeros((nU, q, q))
        for a in range(q):
            wa = w * X[:, a]
            for b_ in range(a, q):
                v = np.bincount(u, wa * X[:, b_], nU)
                self.Sxx[:, a, b_] = v
                self.Sxx[:, b_, a] = v
        self.Sy = np.stack([np.bincount(u, w * Y[:, j], nU) for j in range(B)], 1)
        self.Sxy = np.zeros((nU, q, B))
        for a in range(q):
            wa = w * X[:, a]
            for j in range(B):
                self.Sxy[:, a, j] = np.bincount(u, wa * Y[:, j], nU)
        self.n = np.bincount(u, None, nU).astype(np.int64)


def _within(Sw, Sx, Sxx, Sy, Sxy, inplace: bool = False, chunk: int = 100_000):
    """
    去中心化交叉积：返回 ybar (n,B)、xbar (n,q)、Wxx (n,q,q)、Wxy (n,q,B)。
    按单元分块计算（避免 n×q×q 的临时数组）；inplace=True 时直接覆盖 Sxx、Sxy（节省一份 n×q×q 内存）。
    """
    sw = np.maximum(Sw, 1e-300)
    ybar = Sy / sw[:, None]
    xbar = Sx / sw[:, None]
    Wxx = Sxx if inplace else np.empty_like(Sxx)
    Wxy = Sxy if inplace else np.empty_like(Sxy)
    n = Sw.shape[0]
    for c in range(0, n, chunk):
        sl = slice(c, min(n, c + chunk))
        Wxx[sl] = Sxx[sl] - Sx[sl, :, None] * xbar[sl, None, :]
        Wxy[sl] = Sxy[sl] - Sx[sl, :, None] * ybar[sl, None, :]
    ok = Sw > 0
    Wxx[~ok] = 0
    Wxy[~ok] = 0
    return ybar, xbar, Wxx, Wxy


def _leave_out_sums(Wxx, Wxy, Sx, xbar, ybar, uq, dSxx, dSxy, chunk: int = 100_000):
    """
    单元 uq 去掉一组观测后的 Σwxxᵀ、Σwxy：由全体观测的 Wxx、Wxy 还原 Sxx = Wxx + Sx x̄ᵀ、Sxy = Wxy + Sx ȳᵀ 再减去该组的和。
    结果写回 dSxx、dSxy（节省内存）并返回。
    """
    m = uq.size
    for c in range(0, m, chunk):
        sl = slice(c, min(m, c + chunk))
        u_ = uq[sl]
        Sxu = Sx[u_]
        dSxx[sl] = Wxx[u_] + Sxu[:, :, None] * xbar[u_][:, None, :] - dSxx[sl]
        dSxy[sl] = Wxy[u_] + Sxu[:, :, None] * ybar[u_][:, None, :] - dSxy[sl]
    return dSxx, dSxy


def _kron_assemble(M: np.ndarray, A: int, q: int) -> np.ndarray:
    """(A·A, q·q) → (A·q, A·q)，行/列序号 a·q + t。"""
    return M.reshape(A, A, q, q).transpose(0, 2, 1, 3).reshape(A * q, A * q)


def normal_terms(ybar, Wxx, Wxy, Z, form: str, ybar2=None, Wxx2=None, Wxy2=None, chunk: int | None = None,
                 rows: np.ndarray | None = None, rows2: np.ndarray | None = None):
    """
    G_b = Σ_i c2_ib (z_i z_iᵀ) ⊗ Wxx_i，h_b = Σ_i c1_ib z_i ⊗ Wxy_ib（linear：c2 = ȳ²，c1 = ȳ；log：c = 1）。
    给出 (ybar2, Wxx2, Wxy2) 时返回差值“新 − 旧”（LOVO 每折的增量）。返回 G (B, Aq, Aq)、h (B, Aq)。
    rows / rows2：只累加这些行（分别索引 ybar、Wxx、Wxy、Z 与 ybar2、Wxx2、Wxy2；避免先复制子集）。
    按单元分块累加（控制临时数组大小）。
    """
    q = Wxx.shape[1]
    n = rows.size if rows is not None else Wxx.shape[0]
    A = Z.shape[1]
    B = ybar.shape[1]
    if chunk is None:
        chunk = int(max(20_000, min(300_000, 4e7 // max(q * q, 1))))
    Gm = np.zeros((B, A * A, q * q))
    hm = np.zeros((B, A, q))
    delta = Wxx2 is not None
    for c in range(0, n, chunk):
        sl = slice(c, min(n, c + chunk))
        m = sl.stop - sl.start
        i1 = rows[sl] if rows is not None else sl
        i2 = rows2[sl] if rows2 is not None else sl
        Zc = Z[i1]
        ZZ = (Zc[:, :, None] * Zc[:, None, :]).reshape(m, A * A)
        Wf = Wxx[i1].reshape(m, q * q)
        Wf2 = Wxx2[i2].reshape(m, q * q) if delta else None
        if form != 'linear':
            D = (Wf2 - Wf) if delta else Wf
            G0 = ZZ.T @ D
            for b in range(B):
                Gm[b] += G0
        for b in range(B):
            if form == 'linear':
                yb = ybar[i1, b]
                if delta:
                    yb2 = ybar2[i2, b]
                    D = (yb2 ** 2)[:, None] * Wf2 - (yb ** 2)[:, None] * Wf
                    E = yb2[:, None] * Wxy2[i2, :, b] - yb[:, None] * Wxy[i1, :, b]
                else:
                    D = (yb ** 2)[:, None] * Wf
                    E = yb[:, None] * Wxy[i1, :, b]
                Gm[b] += ZZ.T @ D
            else:
                E = (Wxy2[i2, :, b] - Wxy[i1, :, b]) if delta else Wxy[i1, :, b]
            hm[b] += Zc.T @ E
    G = np.stack([_kron_assemble(Gm[b], A, q) for b in range(B)])
    h = hm.reshape(B, A * q)
    return G, h


RIDGE_REL = 1e-6      # γ 的岭参数（相对 trace(G)/p）；模型可用 spec['ridge_rel'] 覆盖


def _solve(G, h, ridge_rel: float = RIDGE_REL):
    p = G.shape[-1]
    if p == 0:
        return np.zeros((G.shape[0], 0))
    out = np.zeros((G.shape[0], p))
    for b in range(G.shape[0]):
        lam = ridge_rel * max(np.trace(G[b]) / p, 1e-30)
        try:
            out[b] = np.linalg.solve(G[b] + lam * np.eye(p), h[b])
        except np.linalg.LinAlgError:
            out[b] = np.linalg.lstsq(G[b] + lam * np.eye(p), h[b], rcond=None)[0]
    return out


def effective_beta(Z_rows: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """单元有效系数 β_i = Σ_a z_ia γ_a：Z_rows (m, A)，gamma (B, A, q) → (m, B, q)。"""
    return np.einsum('ma,baq->mbq', Z_rows, gamma, optimize=True)


def anisotropy(dX: np.ndarray, Z_rows: np.ndarray, gamma: np.ndarray, form: str = 'linear', chunk: int = 400_000) -> np.ndarray:
    """Φ (m, B)：linear 1 + β·dx；log exp(β·dx)。dX = x − x̄（m, q）。"""
    m = dX.shape[0]
    B = gamma.shape[0]
    out = np.empty((m, B))
    if gamma.shape[2] == 0:
        out[:] = 1.0
        return out
    for c in range(0, m, chunk):
        sl = slice(c, min(m, c + chunk))
        be = effective_beta(Z_rows[sl], gamma)
        v = np.einsum('mq,mbq->mb', dX[sl], be, optimize=True)
        out[sl] = (1.0 + v) if form == 'linear' else np.exp(v)
    return out


def transform_response(Y: np.ndarray, form: str, eps: np.ndarray | None = None):
    if form == 'linear':
        return Y, None
    if eps is None:
        eps = 0.05 * np.maximum(np.median(Y, axis=0), 1e-6)
    return np.log(np.maximum(Y, 0) + eps[None, :]), eps


# =============================================================================
# 拟合（全部训练观测）与预测（任意几何）
# =============================================================================
class FittedModel:
    def __init__(self, spec, gamma, Z, eps, level, xbar, n_train, band_names, wavelengths):
        self.spec, self.gamma, self.Z, self.eps = spec, gamma, Z, eps
        self.level, self.xbar, self.n_train = level, xbar, n_train
        self.band_names, self.wavelengths = band_names, wavelengths

    @property
    def beta(self):
        """(B, A·q) 展开的系数向量（序号 a·q + t），兼容旧接口。"""
        B, A, q = self.gamma.shape
        return self.gamma.reshape(B, A * q)

    def phi(self, unit: np.ndarray, X: np.ndarray) -> np.ndarray:
        """各向异性因子 Φ (M, B)，以该单元训练观测的平均几何 x̄_i 为参照。"""
        if X.shape[1] == 0:
            return np.ones((len(unit), self.level.shape[1]))
        return anisotropy(X - self.xbar[unit], self.Z[unit], self.gamma, self.spec['form'])

    def predict(self, unit: np.ndarray, X: np.ndarray, irr: np.ndarray | None = None) -> np.ndarray:
        """unit: (M,) 单元号；X: (M,q) 预测变量；irr: (M,B) 辐照度因子（预测除以它，回到观测尺度）。"""
        pred = self.level[unit] * self.phi(unit, X)
        if irr is not None:
            pred = pred / irr
        return pred


def fit(data, spec: dict, Y: np.ndarray | None = None, w: np.ndarray | None = None) -> FittedModel:
    nU = int(data.units['n_points'].size)
    X = design(data.cols, spec, data.units, data.meta['_sza'], data.meta['_saa'])
    Z = modifiers(data.units, spec)
    q, A = X.shape[1], Z.shape[1]
    Y = data['y'].astype(np.float64) if Y is None else Y
    irr = irr_factors(data, spec)
    if irr is not None:
        Y = Y * irr
    w = data['w'].astype(np.float64) if w is None else w
    T, eps = transform_response(Y, spec['form'])
    unit = data['unit'].astype(np.int64)
    st = UnitStats(unit, nU, w, X, T)
    ybar, xbar, Wxx, Wxy = _within(st.Sw, st.Sx, st.Sxx, st.Sy, st.Sxy, inplace=True)
    st.Sxx = st.Sxy = None
    B = Y.shape[1]
    if q:
        G, h = normal_terms(ybar, Wxx, Wxy, Z, spec['form'])
        gamma = _solve(G, h, float(spec.get('ridge_rel', RIDGE_REL))).reshape(B, A, q)
    else:
        gamma = np.zeros((B, A, 0))
    if spec['form'] == 'linear':
        level = ybar
    else:
        phi = anisotropy(X - xbar[unit], Z[unit], gamma, 'log') if q else np.ones((data.n, B))
        num = np.stack([np.bincount(unit, w * Y[:, j], nU) for j in range(B)], 1)
        den = np.stack([np.bincount(unit, w * phi[:, j], nU) for j in range(B)], 1)
        level = num / np.maximum(den, 1e-300)
    return FittedModel(spec, gamma, Z, eps, level, xbar, st.n, data.band_names, data.wavelengths)


# =============================================================================
# 留一视角：标准 LOVO 与空间分块 LOVO
# =============================================================================
def dense_index(data) -> np.ndarray:
    """(nU, K) 观测行号矩阵，无观测为 −1。"""
    nU = int(data.units['n_points'].size)
    K = len(data.scenes)
    R = np.full((nU, K), -1, np.int64)
    R[data['unit'].astype(np.int64), data['k'].astype(np.int64)] = np.arange(data.n)
    return R


def scene_rings(data, gap_deg: float = 4.0) -> list[list[int]]:
    """按各景观测天顶角中位数聚类成“环”（相邻环之间的天顶角间隔 > gap_deg），用于留一环验证。"""
    kk = data['k'].astype(np.int64)
    K = len(data.scenes)
    med = np.array([np.median(data['vza'][kk == k]) if np.any(kk == k) else np.nan for k in range(K)])
    order = np.argsort(med)
    rings, cur = [], [int(order[0])]
    for a, b in zip(order[:-1], order[1:]):
        if med[b] - med[a] > gap_deg:
            rings.append(cur)
            cur = []
        cur.append(int(b))
    rings.append(cur)
    return [sorted(r) for r in rings]


def _group_sums(o_inv: np.ndarray, m: int, w: np.ndarray, X: np.ndarray, T: np.ndarray):
    """按受影响单元（o_inv 为观测 → 单元位置）累加一组观测的 Σw、Σwx、Σwxxᵀ、Σwy、Σwxy、计数。"""
    q, B = X.shape[1], T.shape[1]
    dSw = np.bincount(o_inv, w, m)
    dSx = np.stack([np.bincount(o_inv, w * X[:, a], m) for a in range(q)], 1) if q else np.zeros((m, 0))
    dSxx = np.zeros((m, q, q))
    for a in range(q):
        wa = w * X[:, a]
        for b_ in range(a, q):
            v = np.bincount(o_inv, wa * X[:, b_], m)
            dSxx[:, a, b_] = v
            dSxx[:, b_, a] = v
    dSy = np.stack([np.bincount(o_inv, w * T[:, j], m) for j in range(B)], 1)
    dSxy = np.zeros((m, q, B))
    for a in range(q):
        wa = w * X[:, a]
        for j in range(B):
            dSxy[:, a, j] = np.bincount(o_inv, wa * T[:, j], m)
    dn = np.bincount(o_inv, None, m).astype(np.int64)
    return dSw, dSx, dSxx, dSy, dSxy, dn


def lovo_predict(data, spec: dict, tile_fold: np.ndarray | None = None, n_folds_space: int = 0,
                 min_train: int = 1, log=None, scene_groups: list | None = None) -> dict:
    """
    留一视角预测。返回 {'pred': (N,B) 预测, 'iso': (N,B) 同折各向同性基线（该单元训练视角观测的加权均值，原始尺度）,
                       'n_train': (N,) 训练视角数, 'beta': {(g, f): (B,A,q)}}。
    scene_groups：每折留出的场景组（默认每景一折 = 标准 LOVO；给出“环”则为留一环验证）。
    tile_fold（每个单元的空间分块折号）给出时做“空间分块 LOVO”：对 (场景组 g, 分块折 f)，γ 只用“场景 ∉ g 且单元不在 f 中”
    的观测估计；单元水平仍只用该单元自己的、场景 ∉ g 的观测。
    """
    nU = int(data.units['n_points'].size)
    K = len(data.scenes)
    groups = [[k] for k in range(K)] if scene_groups is None else [list(g) for g in scene_groups]
    X = design(data.cols, spec, data.units, data.meta['_sza'], data.meta['_saa']).astype(np.float32)   # 乘积与求和均为 float64
    Z = modifiers(data.units, spec)
    q, A = X.shape[1], Z.shape[1]
    Y0 = data['y'].astype(np.float64)
    irr = irr_factors(data, spec)
    Y = Y0 * irr if irr is not None else Y0
    w = data['w'].astype(np.float64)
    form = spec['form']
    T, eps = transform_response(Y, form)
    unit = data['unit'].astype(np.int64)
    kk = data['k'].astype(np.int64)
    B = Y.shape[1]
    st = UnitStats(unit, nU, w, X, T)
    SyL = np.stack([np.bincount(unit, w * Y[:, j], nU) for j in range(B)], 1)       # 线性空间（归一化后）
    SyR = np.stack([np.bincount(unit, w * Y0[:, j], nU) for j in range(B)], 1)      # 原始尺度
    ybar, xbar, Wxx, Wxy = _within(st.Sw, st.Sx, st.Sxx, st.Sy, st.Sxy, inplace=True)
    st.Sxx = st.Sxy = None                 # 已由 Wxx、Wxy 覆盖（每折需要的 Σwxxᵀ 由 _leave_out_sums 还原）
    pred = np.full((data.n, B), np.nan, np.float32)
    iso = np.full((data.n, B), np.nan, np.float32)
    ntr = np.zeros(data.n, np.int32)
    betas = {}
    unit_fold = None if tile_fold is None else np.asarray(tile_fold)
    Rm = dense_index(data) if (form != 'linear' and q) else None
    scene_of_group = np.full(K, -1, np.int64)
    for gi, g in enumerate(groups):
        scene_of_group[g] = gi

    space_folds = [None] if unit_fold is None else list(range(int(n_folds_space)))
    tot = {}
    if q:
        for f in space_folds:
            rows_ = None if f is None else np.flatnonzero(unit_fold != f)
            tot[f] = normal_terms(ybar, Wxx, Wxy, Z, form, rows=rows_)
    for gi, grp in enumerate(groups):
        o = np.flatnonzero(scene_of_group[kk] == gi)
        if o.size == 0:
            continue
        uq, o_inv = np.unique(unit[o], return_inverse=True)
        m = uq.size
        dSw, dSx, dSxx, dSy, dSxy, dn = _group_sums(o_inv, m, w[o], X[o], T[o])
        dSyR = np.stack([np.bincount(o_inv, w[o] * Y0[o, j], m) for j in range(B)], 1)
        dSyL = np.stack([np.bincount(o_inv, w[o] * Y[o, j], m) for j in range(B)], 1)
        Sw1 = st.Sw[uq] - dSw
        n1 = st.n[uq] - dn
        Sxx1, Sxy1 = _leave_out_sums(Wxx, Wxy, st.Sx, xbar, ybar, uq, dSxx, dSxy)
        del dSxx, dSxy
        yb1, xb1, Wxx1, Wxy1 = _within(Sw1, st.Sx[uq] - dSx, Sxx1, st.Sy[uq] - dSy, Sxy1, inplace=True)
        del Sxx1, Sxy1
        good_u = (n1 >= min_train) & (Sw1 > 1e-12)
        for f in space_folds:
            sel_u = good_u if f is None else (good_u & (unit_fold[uq] == f))
            if not np.any(sel_u):
                continue
            if q:
                G, h = tot[f]
                cu = np.arange(m) if f is None else np.flatnonzero(unit_fold[uq] != f)
                dG, dh = normal_terms(ybar, Wxx, Wxy, Z, form, yb1, Wxx1, Wxy1, rows=uq[cu], rows2=cu)
                gamma = _solve(G + dG, h + dh, float(spec.get('ridge_rel', RIDGE_REL))).reshape(B, A, q)
            else:
                gamma = np.zeros((B, A, 0))
            betas[(gi, f)] = gamma
            so = sel_u[o_inv]
            oo = o[so]
            pos = o_inv[so]
            us = unit[oo]
            if form == 'linear':
                phi = anisotropy(X[oo] - xb1[pos], Z[us], gamma, 'linear') if q else 1.0
                pr = yb1[pos] * phi
            else:
                # 比值估计：A_i = Σ_train w y / Σ_train w exp(β·(x − x̄))（只用该单元的训练观测）
                if q:
                    rows = Rm[us].copy()
                    rows[:, grp] = -1
                    has = rows >= 0
                    r_ = np.where(has, rows, 0)
                    num = np.zeros((us.size, B))
                    den = np.zeros((us.size, B))
                    for kk2 in range(K):
                        m2 = has[:, kk2]
                        if not m2.any():
                            continue
                        rr = r_[m2, kk2]
                        ph2 = anisotropy(X[rr] - xb1[pos][m2], Z[us[m2]], gamma, 'log')
                        num[m2] += w[rr, None] * Y[rr]
                        den[m2] += w[rr, None] * ph2
                    Al = num / np.maximum(den, 1e-300)
                    pr = Al * anisotropy(X[oo] - xb1[pos], Z[us], gamma, 'log')
                else:
                    pr = (SyL[uq][pos] - dSyL[pos]) / np.maximum(Sw1[pos], 1e-300)[:, None]
            if irr is not None:
                pr = pr / irr[oo]
            pred[oo] = pr
            iso[oo] = (SyR[uq][pos] - dSyR[pos]) / np.maximum(Sw1[pos], 1e-300)[:, None]
            ntr[oo] = n1[pos]
        if log is not None and (gi + 1) % 20 == 0:
            log(f'    {spec["name"]}：{gi + 1}/{len(groups)} 折')
    res = {'pred': pred, 'iso': iso, 'n_train': ntr, 'beta': betas, 'groups': groups}
    ar = spec.get('angular_residual')
    # 释放全局模型的大数组（局部各向异性步骤另行计算所需的量）
    del st, Wxx, Wxy, X, Y, Y0, T, SyL, SyR, tot, Rm
    if ar:
        res['pred_global'] = pred
        res['pred'] = angular_residual_lovo(data, spec, res, ar, min_train=min_train, unit_fold=unit_fold)
        if log is not None:
            log(f'    {spec["name"]}：局部各向异性（{ar}）完成')
    return res


# =============================================================================
# 基线：最近视角、逐单元 RTLSR 核反演
# =============================================================================
def lovo_nearest_view(data, min_train: int = 1) -> np.ndarray:
    """留出 (i,k) 时取单元 i 的训练视角中观测方向与 v_ik 夹角最小的那一景的观测值。"""
    nU = int(data.units['n_points'].size)
    K = len(data.scenes)
    unit = data['unit'].astype(np.int64)
    kk = data['k'].astype(np.int64)
    B = data['y'].shape[1]
    row = np.full((nU, K), -1, np.int64)
    row[unit, kk] = np.arange(data.n)
    V = np.column_stack([data['vx'], data['vy'], data['vz']]).astype(np.float32)
    pred = np.full((data.n, B), np.nan)
    for k in range(K):
        o = np.flatnonzero(kk == k)
        u = unit[o]
        r = row[u]                       # (n_k, K)
        avail = r >= 0
        avail[:, k] = False
        best = np.full(o.size, -np.inf)
        best_r = np.full(o.size, -1, np.int64)
        for k2 in range(K):
            m = avail[:, k2]
            if not m.any():
                continue
            d = np.einsum('ij,ij->i', V[o[m]], V[r[m, k2]])
            upd = d > best[m]
            idx = np.flatnonzero(m)[upd]
            best[idx] = d[upd]
            best_r[idx] = r[m, k2][upd]
        ok = (best_r >= 0) & (avail.sum(1) >= min_train)
        pred[o[ok]] = data['y'][best_r[ok]]
    return pred


def lovo_rtlsr_per_unit(data, min_train: int = 3, ridge: float = 0.05) -> np.ndarray:
    """逐单元的 RTLSR 核反演：y = f_iso + f_vol Kvol + f_geo Kgeo，岭回归（只约束核系数）。留一视角用充分统计量。"""
    nU = int(data.units['n_points'].size)
    kv, kg = rtlsr_kernels(data.meta['_sza'][data['k']], data['vza'], data['raa'])
    X = np.column_stack([np.ones(data.n), kv, kg])
    Y = data['y'].astype(np.float64)
    w = data['w'].astype(np.float64)
    unit = data['unit'].astype(np.int64)
    p, B = 3, Y.shape[1]
    XX = np.zeros((nU, p, p))
    for a in range(p):
        for b in range(p):
            XX[:, a, b] = np.bincount(unit, w * X[:, a] * X[:, b], nU)
    XY = np.stack([np.stack([np.bincount(unit, w * X[:, a] * Y[:, j], nU) for j in range(B)], 1) for a in range(p)], 1)
    n = np.bincount(unit, None, nU)
    pred = np.full((data.n, B), np.nan)
    L = np.zeros((p, p))
    L[1, 1] = L[2, 2] = 1.0
    for c in range(0, data.n, 2_000_000):
        sl = slice(c, min(data.n, c + 2_000_000))
        uu = unit[sl]
        A = XX[uu] - w[sl, None, None] * X[sl][:, :, None] * X[sl][:, None, :]
        sw = A[:, 0, 0]
        A = A + ridge * sw[:, None, None] * L[None]
        A[:, 0, 0] += 1e-12
        bb = XY[uu] - w[sl, None, None] * X[sl][:, :, None] * Y[sl][:, None, :]
        ok = (n[uu] - 1) >= min_train
        sol = np.linalg.solve(A[ok], bb[ok])           # (m,p,B)
        pr = np.full((uu.size, B), np.nan)
        pr[ok] = np.einsum('mp,mpb->mb', X[sl][ok], sol)
        pred[sl] = pr
    return pred


# =============================================================================
# 未观测单元（整块留出）：由 LiDAR 结构与光照属性预测单元水平
# =============================================================================
UNIT_FEATURES = ['sun_visibility', 'sky_view_factor', 'depth_below_canopy_m', 'height_above_ground_m', 'intensity']


def structure_level_model(units: dict, level: np.ndarray, train_units: np.ndarray, weight: np.ndarray | None = None):
    """
    log(单元水平) ~ f(UNIT_FEATURES)，逐波段。优先用梯度提升回归树（sklearn HistGradientBoostingRegressor，
    不外推、对异常值稳健）；没有 sklearn 时用线性模型。特征先裁剪到训练集 1–99% 分位数，预测再裁剪到训练集水平范围。
    返回预测函数 predict(units_idx) → (n, B)。
    """
    feats = [c for c in UNIT_FEATURES + ['nz', 'normal_conf', 'top_nz', 'edge_distance_m'] if c in units]
    F = np.column_stack([np.asarray(units[c], dtype=np.float64) for c in feats])
    med = np.nanmedian(F[train_units], axis=0)
    F = np.where(np.isfinite(F), F, med)
    lo, hi = np.percentile(F[train_units], 1, axis=0), np.percentile(F[train_units], 99, axis=0)
    F = np.clip(F, lo, hi)
    L = np.log(np.maximum(level, 1e-5))
    Lmin, Lmax = L[train_units].min(0), L[train_units].max(0)
    models = []
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(0)
        tu = train_units if train_units.size <= 300_000 else rng.choice(train_units, 300_000, replace=False)
        for j in range(level.shape[1]):
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
            m.fit(F[tu], L[tu, j])
            models.append(('hgb', m))
    except ImportError:
        mu, sd = F[train_units].mean(0), F[train_units].std(0) + 1e-9
        D = np.column_stack([np.ones(len(F)), (F - mu) / sd])
        for j in range(level.shape[1]):
            models.append(('lin', np.linalg.lstsq(D[train_units], L[train_units, j], rcond=None)[0]))
    resid = []
    for j, (kind, m) in enumerate(models):
        if kind == 'hgb':
            pj = m.predict(F[train_units])
        else:
            mu, sd = F[train_units].mean(0), F[train_units].std(0) + 1e-9
            pj = np.column_stack([np.ones(train_units.size), (F[train_units] - mu) / sd]) @ m
        resid.append(L[train_units, j] - pj)
    smear = np.array([np.mean(np.exp(r)) for r in resid])

    def predict(units_idx):
        out = np.empty((len(units_idx), level.shape[1]))
        for j, (kind, m) in enumerate(models):
            if kind == 'hgb':
                pj = m.predict(F[units_idx])
            else:
                mu, sd = F[train_units].mean(0), F[train_units].std(0) + 1e-9
                pj = np.column_stack([np.ones(len(units_idx)), (F[units_idx] - mu) / sd]) @ m
            out[:, j] = np.exp(np.clip(pj, Lmin[j], Lmax[j])) * smear[j]
        return out
    return predict


# =============================================================================
# 单元局部各向异性：观测方向域上的残差插值
# =============================================================================
def needs_phase(params: dict | None) -> bool:
    return bool(params) and abs(float(params.get('phase_ratio', 1.0)) - 1.0) > 1e-9


def phase_angles(data) -> np.ndarray:
    """各观测的相位角（弧度，float32）。"""
    return np.arccos(np.clip(np.asarray(data['cos_phase'], np.float64), -1.0, 1.0)).astype(np.float32)


def _robust_scale(rho: np.ndarray, has: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """每个目标观测（单元）、每个波段的训练残差稳健尺度 1.4826·median|ρ|（只用有观测的训练视角），下限 floor。"""
    a = np.sort(np.where(has[:, :, None], np.abs(rho), np.inf).astype(np.float32), axis=1)     # 缺测排在最后
    cnt = has.sum(1)                                                                              # (n,)
    lo = np.clip((cnt - 1) // 2, 0, a.shape[1] - 1)
    hi = np.clip(cnt // 2, 0, a.shape[1] - 1)
    rows = np.arange(a.shape[0])
    med = 0.5 * (a[rows, lo, :] + a[rows, hi, :])
    med = np.where((cnt > 0)[:, None] & np.isfinite(med), med, floor)
    return np.maximum(1.4826 * med, floor).astype(np.float32)


def _huber_location(rho: np.ndarray, ww: np.ndarray, has: np.ndarray, sc: np.ndarray, c: float, n_iter: int = 4) -> np.ndarray:
    """训练残差的加权 Huber 位置估计 μ (n,B)（尺度 sc 固定）。"""
    wv = np.where(has, ww, 0.0).astype(np.float64)[:, :, None]
    mu = np.zeros(sc.shape, np.float64)
    for _ in range(n_iter):
        r = (rho - mu[:, None, :]) / sc[:, None, :]
        hw = np.minimum(1.0, c / np.maximum(np.abs(r), 1e-9))
        num = np.sum(wv * hw * rho, axis=1)
        den = np.sum(wv * hw, axis=1)
        mu = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return mu


def drift_arrays(cols: dict, params: dict | None):
    """单元局部各向异性的外部漂移变量（LiDAR 渲染的足迹描述量）：返回 (N, p) float32 或 None。"""
    names = list((params or {}).get('drift') or [])
    if not names:
        return None
    return np.column_stack([np.nan_to_num(np.asarray(cols[n_], dtype=np.float32), nan=0.0) for n_ in names]).astype(np.float32)


def apply_local(pb: np.ndarray, Yk: np.ndarray, fit_: np.ndarray, ang: np.ndarray, ww: np.ndarray, has: np.ndarray,
                Vtr: np.ndarray, params: dict, irr_t: np.ndarray | None = None, Gtr: np.ndarray | None = None,
                g_t: np.ndarray | None = None, Dtr: np.ndarray | None = None, d_t: np.ndarray | None = None) -> np.ndarray:
    """
    用单元训练视角的残差修正目标方向的全局预测 pb（原始尺度）。Yk、fit_ (n,K,B) 为训练视角的观测与全局拟合（辐照度归一化尺度）。
    params：method（kernel / kriging）及其参数；pool（0–1，跨波段合并残差的比例）；additive（加性残差）；clip（相对残差截断）；
            robust_level（Huber 常数 c：单元水平改用训练残差的稳健位置估计，减少个别异常训练视角对水平的影响）；
            robust（Huber 常数 c：训练视角的标准化残差 s = RMS_b(ρ_b/σ_b) 超过 c 时，克里金块金按 (s/c)² 放大）；
            σ_b = 1.4826·median|ρ_b|（该单元的训练视角）。
    """
    B = pb.shape[1]
    par = {k_: v_ for k_, v_ in params.items() if k_ not in ('clip', 'pool', 'additive', 'robust', 'robust_level', 'robust_floor')}
    if params.get('additive'):
        ea = np.where(has[:, :, None], Yk - fit_, 0.0).astype(np.float32)
        eh = interp_residuals(ea, ang, ww, has, par, Vtr, Gtr, g_t, Dtr=Dtr, d_t=d_t)
        return pb + eh / (irr_t if irr_t is not None else 1.0)
    rho = np.where(has[:, :, None], Yk / np.where(np.abs(fit_) > 1e-9, fit_, np.nan) - 1.0, 0.0)
    lo, hi = params.get('clip', (-1.0, 3.0))
    rho = np.nan_to_num(np.clip(rho, lo, hi), nan=0.0).astype(np.float32)
    mix = float(params.get('pool', 0.0) or 0.0)
    if mix > 0 and has.any():
        # 各波段残差按 1/方差加权平均后，再按各波段的残差幅度缩放（只用训练视角的残差）
        var_b = np.array([np.mean(rho[:, :, b][has] ** 2) for b in range(B)]) + 1e-6
        wb = (1.0 / var_b) / np.sum(1.0 / var_b)
        pooled = np.einsum('nkb,b->nk', rho, wb.astype(np.float32))
        rho = ((1.0 - mix) * rho + mix * pooled[:, :, None]
               * np.sqrt(var_b / np.mean(var_b))[None, None, :].astype(np.float32)).astype(np.float32)
    c_lev = params.get('robust_level')
    c_kr = params.get('robust')
    nug_mult = None
    if c_lev or c_kr:
        sc = _robust_scale(rho, has, float(params.get('robust_floor', 0.02)))
        if c_lev:
            mu = _huber_location(rho.astype(np.float64), ww, has, sc.astype(np.float64), float(c_lev))
            # μ = −1 只出现在退化情形（该单元所有训练视角的残差都截断到 −1：观测为 0 或全局因子 ≤ 0）；
            # 此时结果为非有限值，由调用方退回全局预测
            with np.errstate(divide='ignore', invalid='ignore'):
                rho = np.where(has[:, :, None], (1.0 + rho) / (1.0 + mu[:, None, :]) - 1.0, 0.0).astype(np.float32)
            pb = pb * (1.0 + mu)
        if c_kr:
            s_k = np.sqrt(np.mean((rho / sc[:, None, :]) ** 2, axis=2))           # (n,K)
            nug_mult = np.where(has, np.maximum(1.0, (s_k / float(c_kr)) ** 2), 1.0).astype(np.float32)
    rh = interp_residuals(rho, ang, ww, has, par, Vtr, Gtr, g_t, nug_mult=nug_mult, Dtr=Dtr, d_t=d_t)
    return pb * (1.0 + rh)


def angular_residual_lovo(data, spec: dict, base: dict, ar_params: dict, min_train: int = 1, chunk: int = 50_000,
                          unit_fold: np.ndarray | None = None) -> np.ndarray:
    """
    在 LOVO 基础预测上加入单元局部各向异性：对留出观测 (i,k)，用同一折的 γ_k 与单元水平（不含场景 k）计算单元 i
    各训练视角 k' 的残差 ρ_ik' = ỹ_ik' / [ȳ_i Φ_k(x_ik')] − 1，在观测方向域上插值到 v_ik（见 interp_residuals、apply_local），
    ŷ_ik = ŷ_ik^base · (1 + ρ̂_ik)。只用训练场景的观测，留一视角严格成立。返回修正后的预测 (N,B)。
    """
    K = len(data.scenes)
    X = design(data.cols, spec, data.units, data.meta['_sza'], data.meta['_saa']).astype(np.float32)
    Z = modifiers(data.units, spec).astype(np.float32)
    q = X.shape[1]
    Y0 = data['y'].astype(np.float64)
    irr = irr_factors(data, spec)
    Yt = (Y0 * irr if irr is not None else Y0).astype(np.float32)
    w = data['w'].astype(np.float32)
    V = np.column_stack([data['vx'], data['vy'], data['vz']]).astype(np.float32)
    Rm = dense_index(data)
    kk = data['k'].astype(np.int64)
    unit = data['unit'].astype(np.int64)
    B = Y0.shape[1]
    out = np.array(base['pred'], copy=True)
    Gall = phase_angles(data) if needs_phase(ar_params) else None
    Dall = drift_arrays(data.cols, ar_params)
    folds = [None] if unit_fold is None else sorted(set(int(f) for f in np.unique(unit_fold)))
    linear = spec['form'] == 'linear'
    groups = base.get('groups') or [[k] for k in range(K)]
    scene_of_group = np.full(K, -1, np.int64)
    for gi, g in enumerate(groups):
        scene_of_group[g] = gi
    for gi, grp in enumerate(groups):
        for f in folds:
            sel = (scene_of_group[kk] == gi) & np.all(np.isfinite(base['pred']), 1)
            if f is not None:
                sel &= unit_fold[unit] == f
            o_all = np.flatnonzero(sel)
            gamma = base['beta'].get((gi, f))
            if gamma is None or o_all.size == 0:
                continue
            gamma = gamma.astype(np.float32)
            for c in range(0, o_all.size, chunk):
                o = o_all[c:c + chunk]
                u = unit[o]
                rows = Rm[u]                                   # (n, K)
                rows[:, grp] = -1
                has = rows >= 0
                if not has.any():
                    continue
                r_ = np.where(has, rows, 0)
                ww = np.where(has, w[r_], 0.0).astype(np.float32)          # (n,K)
                sw = ww.sum(1)
                ok = (has.sum(1) >= min_train) & (sw > 0)
                Yk = Yt[r_]                                    # (n,K,B)
                ybar = np.einsum('nk,nkb->nb', ww, Yk) / np.maximum(sw, 1e-12)[:, None]
                if q:
                    Xk = X[r_]                                 # (n,K,q)
                    xbar = np.einsum('nk,nkq->nq', ww, Xk) / np.maximum(sw, 1e-12)[:, None]
                    be = np.einsum('na,baq->nbq', Z[u], gamma, optimize=True)        # (n,B,q)
                    v_ = np.einsum('nkq,nbq->nkb', Xk - xbar[:, None, :], be, optimize=True)
                    phi = (1.0 + v_) if linear else np.exp(v_)
                else:
                    phi = np.ones((o.size, K, B), np.float32)
                fit_ = ybar[:, None, :] * phi
                Vtr = V[r_]
                ang = np.arccos(np.clip(np.einsum('nd,nkd->nk', V[o], Vtr), -1.0, 1.0)).astype(np.float32)
                corr = apply_local(out[o].astype(np.float64), Yk, fit_, ang, ww, has, Vtr, ar_params,
                                   irr[o] if irr is not None else None,
                                   Gall[r_] if Gall is not None else None, Gall[o] if Gall is not None else None,
                                   Dall[r_] if Dall is not None else None, Dall[o] if Dall is not None else None)
                ok &= np.all(np.isfinite(corr), 1)              # 退化单元（局部修正非有限）退回全局预测，与 local_correct_split 相同
                out[o] = np.where(ok[:, None], corr, out[o])
    return out


def local_correct_split(data, spec: dict, fm: 'FittedModel', train_mask: np.ndarray, te: np.ndarray, pred_te: np.ndarray,
                        ar_params: dict, chunk: int = 50_000) -> np.ndarray:
    """
    训练 / 检验按场景划分时（场景数敏感性）的单元局部各向异性修正：单元 i 在训练场景中的观测相对全局拟合 fm 的残差，
    在观测方向域上插值到检验观测 te 的方向（apply_local），返回修正后的预测 (len(te), B)。只用训练场景的观测。
    """
    unit = data['unit'].astype(np.int64)
    kk = data['k'].astype(np.int64)
    tr_rows = np.flatnonzero(train_mask)
    tr_sc = np.unique(kk[tr_rows])
    sza, saa = data.meta['_sza'], data.meta['_saa']
    X_tr = design({c_: v_[tr_rows] for c_, v_ in data.cols.items()}, spec, data.units, sza, saa)
    irr = irr_factors(data, spec)
    Y0 = data['y'].astype(np.float64)
    Yn_tr = (Y0[tr_rows] * irr[tr_rows] if irr is not None else Y0[tr_rows]).astype(np.float32)
    fit_tr = (fm.level[unit[tr_rows]] * fm.phi(unit[tr_rows], X_tr)).astype(np.float32)      # 辐照度归一化尺度
    del X_tr
    pos = np.full(data.n, -1, np.int64)
    pos[tr_rows] = np.arange(tr_rows.size)
    Rm = dense_index(data)[:, tr_sc]
    V = np.column_stack([data['vx'], data['vy'], data['vz']]).astype(np.float32)
    w = data['w'].astype(np.float32)
    Gall = phase_angles(data) if needs_phase(ar_params) else None
    Dall = drift_arrays(data.cols, ar_params)
    out = np.array(pred_te, dtype=np.float64, copy=True)
    for c in range(0, te.size, chunk):
        o = te[c:c + chunk]
        rows = Rm[unit[o]]
        has = rows >= 0
        if not has.any():
            continue
        r_ = np.where(has, rows, 0)
        p_ = np.where(has, pos[r_], 0)
        ww = np.where(has, w[r_], 0.0).astype(np.float32)
        Vtr = V[r_]
        ang = np.arccos(np.clip(np.einsum('nd,nkd->nk', V[o], Vtr), -1.0, 1.0)).astype(np.float32)
        corr = apply_local(out[c:c + chunk], Yn_tr[p_], fit_tr[p_], ang, ww, has, Vtr, ar_params, None,
                           Gall[r_] if Gall is not None else None, Gall[o] if Gall is not None else None,
                           Dall[r_] if Dall is not None else None, Dall[o] if Dall is not None else None)
        ok = has.any(1) & np.all(np.isfinite(corr), 1)
        out[c:c + chunk] = np.where(ok[:, None], corr, out[c:c + chunk])
    return out


def angular_residual_grid(data, spec: dict, base: dict, variants: list, report_idx: list, ndvi_idx,
                          min_train: int = 3, chunk: int = 50_000, log=None) -> dict:
    """
    在同一组 LOVO 基础预测上，一次性评价多组局部各向异性设置（与 angular_residual_lovo 完全相同的修正，只用训练景）。
    variants：[(标签, 参数字典), ...]（参数同 apply_local / interp_residuals）。
    返回 {标签: {响应: {'R2', 'R2_dir', 'n'}}}，另含 'base'（无局部各向异性）。
    """
    K = len(data.scenes)
    X = design(data.cols, spec, data.units, data.meta['_sza'], data.meta['_saa']).astype(np.float32)
    Z = modifiers(data.units, spec).astype(np.float32)
    q = X.shape[1]
    Y0 = data['y'].astype(np.float64)
    irr = irr_factors(data, spec)
    Yt = (Y0 * irr if irr is not None else Y0).astype(np.float32)
    w = data['w'].astype(np.float32)
    V = np.column_stack([data['vx'], data['vy'], data['vz']]).astype(np.float32)
    Gall = phase_angles(data) if any(needs_phase(p_) for _, p_ in variants) else None
    Dcache = {}
    for _, p_ in variants:
        key_ = tuple(p_.get('drift') or [])
        if key_ and key_ not in Dcache:
            Dcache[key_] = drift_arrays(data.cols, p_)
    Rm = dense_index(data)
    kk = data['k'].astype(np.int64)
    unit = data['unit'].astype(np.int64)
    B = Y0.shape[1]
    nC = len(variants)
    names = [data.band_names[j] for j in report_idx] + (['NDVI'] if ndvi_idx is not None else [])
    R = len(names)
    sse = np.zeros((nC + 1, R))
    sse_iso = np.zeros(R)
    sy = np.zeros(R)
    syy = np.zeros(R)
    nobs = 0
    linear = spec['form'] == 'linear'
    groups = base.get('groups') or [[k] for k in range(K)]
    scene_of_group = np.full(K, -1, np.int64)
    for gi, g in enumerate(groups):
        scene_of_group[g] = gi

    def ndvi(P):
        r = np.maximum(P[:, ndvi_idx[0]], 0)
        n = np.maximum(P[:, ndvi_idx[1]], 0)
        with np.errstate(all='ignore'):
            v = (n - r) / (n + r)
        return np.nan_to_num(v, nan=0.0)

    def resp(P):
        return [P[:, j] for j in report_idx] + ([ndvi(P)] if ndvi_idx is not None else [])

    t0 = time.time()
    for gi, grp in enumerate(groups):
        sel = (scene_of_group[kk] == gi) & np.all(np.isfinite(base['pred']), 1) & (base['n_train'] >= min_train)
        o_all = np.flatnonzero(sel)
        gamma = base['beta'].get((gi, None))
        if gamma is None or o_all.size == 0:
            continue
        gamma = gamma.astype(np.float32)
        for c in range(0, o_all.size, chunk):
            o = o_all[c:c + chunk]
            u = unit[o]
            rows = Rm[u]
            rows[:, grp] = -1
            has = rows >= 0
            r_ = np.where(has, rows, 0)
            ww = np.where(has, w[r_], 0.0).astype(np.float32)
            sw = ww.sum(1)
            Yk = Yt[r_]
            ybar = np.einsum('nk,nkb->nb', ww, Yk) / np.maximum(sw, 1e-12)[:, None]
            if q:
                Xk = X[r_]
                xbar = np.einsum('nk,nkq->nq', ww, Xk) / np.maximum(sw, 1e-12)[:, None]
                be = np.einsum('na,baq->nbq', Z[u], gamma, optimize=True)
                v_ = np.einsum('nkq,nbq->nkb', Xk - xbar[:, None, :], be, optimize=True)
                phi = (1.0 + v_) if linear else np.exp(v_)
            else:
                phi = np.ones((o.size, K, B), np.float32)
            fit_ = ybar[:, None, :] * phi
            Vtr = V[r_]
            ang = np.arccos(np.clip(np.einsum('nd,nkd->nk', V[o], Vtr), -1.0, 1.0)).astype(np.float32)
            Gtr = Gall[r_] if Gall is not None else None
            g_t = Gall[o] if Gall is not None else None
            tv = resp(Y0[o])
            iv = resp(base['iso'][o].astype(np.float64))
            for ri in range(R):
                sse_iso[ri] += np.sum((tv[ri] - iv[ri]) ** 2)
                sy[ri] += tv[ri].sum()
                syy[ri] += np.sum(tv[ri] ** 2)
            nobs += o.size
            pb = base['pred'][o].astype(np.float64)
            for ri, pv in enumerate(resp(pb)):
                sse[nC, ri] += np.sum((tv[ri] - pv) ** 2)
            irr_o = irr[o] if irr is not None else None
            for ci, (_, par) in enumerate(variants):
                Dv_ = Dcache.get(tuple(par.get('drift') or []))
                pv_all = apply_local(pb, Yk, fit_, ang, ww, has, Vtr, par, irr_o, Gtr, g_t,
                                     Dv_[r_] if Dv_ is not None else None, Dv_[o] if Dv_ is not None else None)
                pv_all = np.where(np.all(np.isfinite(pv_all), 1)[:, None], pv_all, pb)      # 退化单元退回全局预测
                for ri, pv in enumerate(resp(pv_all)):
                    sse[ci, ri] += np.sum((tv[ri] - pv) ** 2)
        if log is not None and (gi + 1) % 20 == 0:
            log(f'    局部各向异性网格：{gi + 1}/{len(groups)} 折（{time.time() - t0:.0f}s）')
    sst = syy - sy ** 2 / max(nobs, 1)
    out = {}
    for ci in range(nC + 1):
        lab = 'base' if ci == nC else variants[ci][0]
        out[lab] = {names[ri]: {'n': int(nobs), 'R2': float(1 - sse[ci, ri] / sst[ri]), 'R2_dir': float(1 - sse[ci, ri] / sse_iso[ri])}
                    for ri in range(R)}
    return out


# =============================================================================
# 单元局部各向异性的插值器：高斯核平滑（kernel）或简单克里金（kriging）
# =============================================================================
def _band_param(v, B: int) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).ravel()
    return np.full(B, float(a[0])) if a.size == 1 else a.astype(np.float64)


def interp_residuals(rho: np.ndarray, ang: np.ndarray, ww: np.ndarray, has: np.ndarray, params: dict,
                     Vtr: np.ndarray | None = None, Gtr: np.ndarray | None = None,
                     g_t: np.ndarray | None = None, nug_mult: np.ndarray | None = None,
                     Dtr: np.ndarray | None = None, d_t: np.ndarray | None = None) -> np.ndarray:
    """
    rho (n,K,B) 训练视角的相对残差；ang (n,K) 目标方向与训练视角方向的夹角（弧度）；ww (n,K) 观测权重；has (n,K) 是否有观测；
    Vtr (n,K,3) 训练视角方向（kriging 用）；Gtr (n,K)、g_t (n,) 训练视角与目标方向的相位角（弧度，phase_ratio ≠ 1 时用）。
    返回目标方向的残差估计 ρ̂ (n,B)。
    方向距离：d² = θ² + (r² − 1)·Δg²，r = phase_ratio（r = 1 为各向同性的方向夹角；r > 1 时沿相位角方向相关性衰减更快，
             即把方向差分解为“相位角差 Δg”与“绕太阳方向的旋转”两部分，分别以 θc/r 与 θc 为尺度；|Δg| ≤ θ，故 d² ≥ 0）。
    method = 'kernel'：ρ̂ = Σ K w ρ / (Σ K w + λ)，K = exp(−d²/2θ0²)（θ0、λ 可逐波段给出）；
    method = 'kriging'：取距离最小的 m 个训练视角，协方差 C(d)（单位基台；cov='gauss' 为 exp(−d²/2θc²)，
             'exp' 为 exp(−d/θc)，'m32' 为 Matérn-3/2 (1+√3d/θc)·exp(−√3d/θc)），
             噪声方差 η·(w_ref/w)^p（p = w_power，默认 1），ρ̂ = c_tᵀ (C + N)⁻¹ ρ（简单克里金，远离训练视角时自动收缩到 0）。
    外部漂移（drift，kriging 时）：Dtr (n,K,p)、d_t (n,p) 为训练视角与目标方向的 LiDAR 足迹描述量（如 f_sun）。把单元自己的
             斜率 b ~ N(0, τ²) 视为随机效应：ρ(v) = b·(f(v) − f̄_i) + ε(v)，等价于在协方差中加入 τ²·(f_j − f̄)·(f_l − f̄)
             （目标与训练视角之间加 τ²·(f* − f̄)·(f_j − f̄)），f̄_i 为该单元训练视角的加权均值；τ = drift_tau（相对基台，可逐变量给出）。
             这样目标方向的足迹组成（LiDAR 在该方向渲染的受光比例等）与训练视角不同时，预测按该单元自己的敏感度变化。
    """
    n, K, B = rho.shape
    method = params.get('method', 'kernel')
    r_ph = float(params.get('phase_ratio', 1.0))
    use_ph = (abs(r_ph - 1.0) > 1e-9) and (Gtr is not None) and (g_t is not None)
    d2 = ang.astype(np.float32) ** 2
    if use_ph:
        d2 = np.maximum(d2 + np.float32(r_ph * r_ph - 1.0) * (np.asarray(g_t, np.float32)[:, None] - Gtr) ** 2, 0.0)
    if method == 'kernel':
        th0 = np.radians(_band_param(params.get('theta0_deg', 7.5), B))
        lam = _band_param(params.get('lambda', 0.25), B)
        if nug_mult is not None:
            ww = ww / nug_mult
        if np.all(th0 == th0[0]):
            kw = np.where(has, np.exp(-d2 / np.float32(2.0 * th0[0] ** 2)) * ww, 0.0).astype(np.float32)
            num = np.einsum('nk,nkb->nb', kw, rho)
            den = kw.sum(1)[:, None] + lam[None, :]
        else:
            num = np.empty((n, B), np.float32)
            den = np.empty((n, B), np.float32)
            for b in range(B):
                kw = np.where(has, np.exp(-d2 / np.float32(2.0 * th0[b] ** 2)) * ww, 0.0).astype(np.float32)
                num[:, b] = np.einsum('nk,nk->n', kw, rho[:, :, b])
                den[:, b] = kw.sum(1) + lam[b]
        return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
    # ---- kriging ----
    m = int(min(params.get('m_nearest', 12), K))
    thc = np.radians(_band_param(params.get('theta0_deg', 8.0), B))
    eta = _band_param(params.get('nugget', 1.0), B)
    wref = float(params.get('w_ref', 0.6))
    wpow = float(params.get('w_power', 1.0))
    a = np.where(has, d2, np.inf)
    idx = np.argpartition(a, m - 1, axis=1)[:, :m]
    hs = np.take_along_axis(has, idx, 1)
    dt2 = np.where(hs, np.take_along_axis(d2, idx, 1).astype(np.float64), 0.0)       # 目标—训练视角距离²
    wsel = np.take_along_axis(ww, idx, 1).astype(np.float64)
    rows = np.arange(n)[:, None]
    Vs = Vtr[rows, idx].astype(np.float64)                          # (n,m,3)
    rs = rho[rows, idx].astype(np.float64)                          # (n,m,B)
    cosjl = np.clip(np.einsum('nmd,npd->nmp', Vs, Vs), -1.0, 1.0)
    djl2 = np.arccos(cosjl) ** 2                                    # 训练视角之间的距离²
    if use_ph:
        Gs = np.take_along_axis(Gtr, idx, 1).astype(np.float64)
        djl2 = np.maximum(djl2 + (r_ph * r_ph - 1.0) * (Gs[:, :, None] - Gs[:, None, :]) ** 2, 0.0)
    cov = str(params.get('cov', 'gauss'))

    def kfun(t2, tc):
        if cov == 'exp':
            return np.exp(-np.sqrt(t2) / tc)
        if cov == 'm32':
            s_ = np.sqrt(3.0 * t2) / tc
            return (1.0 + s_) * np.exp(-s_)
        return np.exp(-t2 / (2.0 * tc ** 2))

    drift_C = drift_c = None
    tau = params.get('drift_tau')
    if Dtr is not None and d_t is not None and tau is not None:
        p_ = Dtr.shape[2]
        t2 = np.asarray(tau, dtype=np.float64).ravel() ** 2
        t2 = np.full(p_, t2[0]) if t2.size == 1 else t2
        wv = np.where(has, ww, 0.0).astype(np.float64)
        fbar = np.einsum('nk,nkp->np', wv, Dtr.astype(np.float64)) / np.maximum(wv.sum(1), 1e-12)[:, None]
        Fs = np.where(hs[:, :, None], Dtr[rows, idx].astype(np.float64) - fbar[:, None, :], 0.0)       # (n,m,p)
        ft = d_t.astype(np.float64) - fbar                                                               # (n,p)
        drift_C = np.einsum('nmp,nlp,p->nml', Fs, Fs, t2)
        drift_c = np.einsum('nmp,np,p->nm', Fs, ft, t2)
    eye = np.eye(m)[None]
    out = np.zeros((n, B), np.float32)
    groups = {}
    for b in range(B):
        groups.setdefault((float(thc[b]), float(eta[b])), []).append(b)
    wfac = np.maximum(wsel / wref, 1e-3) ** wpow if wpow != 0 else np.ones_like(wsel)
    if nug_mult is not None:
        wfac = wfac / np.take_along_axis(nug_mult, idx, 1).astype(np.float64)
    for (tc, et), bands in groups.items():
        C = kfun(djl2, tc)
        ct = kfun(dt2, tc)
        if drift_C is not None:
            C = C + drift_C
            ct = ct + drift_c
        nug = et / np.maximum(wfac, 1e-6)
        C = C + eye * nug[:, :, None]
        msk = ~hs
        C = np.where(msk[:, :, None] | msk[:, None, :], 0.0, C) + eye * msk[:, :, None]
        ct = np.where(hs, ct, 0.0)
        alpha = np.linalg.solve(C, ct[:, :, None])[:, :, 0]          # (n,m)
        for b in bands:
            out[:, b] = np.einsum('nm,nm->n', alpha, rs[:, :, b])
    return out
