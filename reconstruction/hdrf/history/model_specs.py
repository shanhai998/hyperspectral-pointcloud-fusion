"""Study specifications used by radiometric screening and the GLU full-spectrum LOVO entry."""
from copy import deepcopy

from ..model import AR_FINAL, G_GEOMETRY, SPLINE_RIDGE

_LIDAR_TERMS = [
    'f_sun', 'f_sun_small', 'f_sun_mid', 'f_sun_ctx', 'svf_fp', 'p_fore', 'p_back',
    'cos_vn', 'cos_v_top',
]
_GLOBAL = {
    'terms': G_GEOMETRY + _LIDAR_TERMS,
    'irradiance': False,
    'ridge_rel': SPLINE_RIDGE,
    'form': 'linear',
    'strata': None,
    'modifiers': [],
    'hot_width': 0.3,
}
MODEL_SPECS = {
    'GL': {
        **_GLOBAL,
        'desc': 'S2：G + LiDAR 描述量 L（足迹受光比例 ×4、足迹 SVF、前景/背景比例、单元与冠层顶面朝向）＝ GLU 结构扩展的全局部分',
    },
    'GLU': {
        **_GLOBAL,
        'angular_residual': AR_FINAL,
        'global_model': 'GL',
        'desc': 'GLU 结构扩展对照：G + L + U（保留原历史数值配置）',
    },
}


def get_spec(name):
    spec = deepcopy(MODEL_SPECS[name])
    spec['name'] = name
    return spec
