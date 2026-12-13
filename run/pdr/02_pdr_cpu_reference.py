"""Native PDR native reference in the existing MKL CPU environment.

This helper is called by 01_run_pdr_full_spectrum.py. Paths below are embedded
defaults; the runner supplies its own input/output paths through environment.
No production observations or model source are changed.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths

import os, json, hashlib, importlib.util
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
PROJECT = Path(os.environ.get('HPF_VERIFY_PROJECT', hpf_paths.CODE_ROOT))
INPUT = Path(os.environ.get('HPF_VERIFY_INPUT', hpf_paths.CACHE_ROOT / 'hpf_pdr/1ha/lovo/verification/sample.npz'))
OUTPUT = Path(os.environ.get('HPF_VERIFY_OUTPUT', hpf_paths.CACHE_ROOT / 'hpf_pdr/1ha/lovo/verification/reference.npz'))


def main():
    core_path=PROJECT/'run/full_spectrum/03_full_spectrum_lovo.py'
    sys.path.insert(0,str(core_path.parent))
    loader=importlib.util.spec_from_file_location('native_pdr_reference_core',core_path)
    core=importlib.util.module_from_spec(loader);sys.modules[loader.name]=core;loader.loader.exec_module(core)
    M=core.M;sample=np.load(INPUT)
    spec=M.get_spec('PDR')
    config={k:v for k,v in spec.items() if k not in ('name','desc','global_model')}
    assert json.dumps(config,sort_keys=True)==str(sample['scientific_config'])
    d=core.ObsData()
    d.cols={k:sample[k] for k in ('k','unit','y','w','vx','vy','vz')}
    d.units={'n_points':np.ones(int(sample['n_units']),np.int32)}
    d.scenes=json.loads(str(sample['scenes']))
    d.meta={'_sza':np.zeros(len(d.scenes)),'_saa':np.zeros(len(d.scenes)),
            'band_names':json.loads(str(sample['band_names']))}
    M.design=lambda *_args:sample['X']
    result=M.lovo_predict(d,spec,min_train=int(sample['min_train']))
    beta=np.stack([result['beta'][(k,None)][:,0,:] for k in range(len(d.scenes))])
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    np.savez(OUTPUT,pred=result['pred'],iso=result['iso'],beta=beta,
             sample_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
             python=sys.executable,numpy=np.__version__)
    print('Independent native PDR reference complete.',flush=True)


if __name__=='__main__':main()
