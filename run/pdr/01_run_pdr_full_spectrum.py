"""Rebuild PDR with fourteen geometry terms and robust same-point residuals.

All 164 bands participate jointly in robustness. Edit embedded parameters and
run. An already completed matching run is validated without rewriting it.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths

import os, json, hashlib, importlib.util, inspect, shutil, time
from history_compat import FINGERPRINT_SCHEMA, display_log
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(key,'1')
sys.dont_write_bytecode=True
PROJECT=hpf_paths.CODE_ROOT
SOURCE_ROOT=hpf_paths.RESULTS_ROOT/'full_spectrum/1ha'
OUTPUT_ROOT=hpf_paths.RESULTS_ROOT/'pdr/1ha'
CACHE_ROOT=(hpf_paths.CACHE_ROOT / 'hpf_pdr/1ha/lovo')
KEEP_CACHE=False
DEFER_CACHE_CLEANUP=False  # Publication entry keeps final outputs only by default.
GLOBAL_UNITS=8192
LOCAL_UNITS=4096
GPU_MEMORY_FRACTION=.70
CORE=PROJECT/'run/full_spectrum/03_full_spectrum_lovo.py'
NATIVE_REFERENCE_PYTHON=hpf_paths.REFERENCE_PYTHON
NATIVE_REFERENCE_HELPER=Path(__file__).with_name('02_pdr_cpu_reference.py')

def main():
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    (OUTPUT_ROOT/'observations').mkdir(exist_ok=True)
    manifest_path=SOURCE_ROOT/'observations/manifest.json'
    destination=OUTPUT_ROOT/'observations/manifest.json'
    if destination.exists():
        assert destination.read_bytes()==manifest_path.read_bytes(),'Input manifest changed'
    else:shutil.copy2(manifest_path,destination)
    sys.path.insert(0,str(CORE.parent))
    loader=importlib.util.spec_from_file_location('pdr_core',CORE)
    core=importlib.util.module_from_spec(loader);sys.modules[loader.name]=core;loader.loader.exec_module(core)
    original_log=core.log
    def pdr_log(message):
        original_log(display_log(message))
    core.log=pdr_log  # Display only; numerical core sources and fingerprint stay intact.
    old_get_spec=core.M.get_spec
    base=old_get_spec('PDR')
    def get_spec(name):
        if name in ('PDR','final','',None):
            s=old_get_spec('PDR');s['name']='PDR';s['desc']='Point-wise Directional Reconstruction: global geometry trend and point-specific directional residuals'
            s['global_model']='geometry_response'
            return s
        return old_get_spec(name)
    core.M.get_spec=get_spec
    core.MODEL_NAME='PDR'  # Select the public model while reusing the unchanged numerical engine.
    core.OUTPUT=OUTPUT_ROOT/'lovo';core.CACHE_ROOT=CACHE_ROOT;core.INPUT_MANIFEST=destination
    core.KEEP_CACHE=KEEP_CACHE;core.DEFER_CACHE_CLEANUP=True  # Export final NDVI eligibility before any cleanup.
    core.WORKERS=1;core.GLOBAL_WORKERS=1;core.GLOBAL_UNITS_PER_CHUNK=GLOBAL_UNITS
    core.GPU_UNITS_PER_CHUNK=LOCAL_UNITS;core.LOCAL_BACKEND='cuda'
    core.PREFETCH_READERS=4;core.PREFETCH_BLOCKS=3
    def check_spec(s):
        assert s['name']=='PDR' and s['terms']==base['terms']
        for key in ('form','irradiance','strata','modifiers','ridge_rel','angular_residual'):
            assert s.get(key)==base.get(key),(key,s.get(key),base.get(key))
    core.check_spec=check_spec
    def fingerprint(manifest):
        scale=manifest['scales']['s0.01']
        paths=[scale['units_npz'],scale['metadata_path']]
        for scene in scale['scenes']:paths.extend([scene['geometry_npz'],scene['values_npy']])
        files=[(str(Path(p).resolve()),Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in paths]
        numerical_functions=['_solve','term_values','hat_basis','design','_robust_scale','_huber_location','apply_local','interp_residuals','_band_param','needs_phase']
        semantic_source='\n'.join(inspect.getsource(getattr(core.M,k)) for k in numerical_functions)
        semantic_source+='\n'+(CORE.parent/'full_spectrum_gpu.py').read_text(encoding='utf-8')
        semantic_source+='\n'.join(inspect.getsource(getattr(core,k)) for k in ('prepare','fit_global','run_predictions','summarize','sufficient_metrics'))
        cfg={k:v for k,v in base.items() if k not in ('name','desc','global_model')}
        identity={'schema':FINGERPRINT_SCHEMA,'files':files,'config':cfg,'g_knots':core.M.G_KNOTS,'v_knots':core.M.V_KNOTS,
                  'wavelengths':manifest['wavelengths_nm'],'scenes':[s['scene_id'] for s in scale['scenes']],
                  'settings':[core.MIN_TRAIN_VIEWS,core.MIN_P_SELF,core.MIN_F_VALID,GLOBAL_UNITS,LOCAL_UNITS]}
        return hashlib.sha256((json.dumps(identity,sort_keys=True)+semantic_source).encode()).hexdigest()
    core.fingerprint=fingerprint
    # Keep the original native estimator in its MKL runtime. CUDA/OpenBLAS
    # rejects a NaN degeneracy that the original caller handles by fallback.
    from pdr_equivalence import install as install_reference_verification
    install_reference_verification(core,PROJECT,NATIVE_REFERENCE_PYTHON,NATIVE_REFERENCE_HELPER)
    import full_spectrum_gpu as gpu
    assert gpu.available();gpu.torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    manifest=json.loads(destination.read_text(encoding='utf-8'))
    # The core fingerprints its configured optimized functions. Capture that
    # identity before any verification/prediction calls can change bindings.
    core.configure_backend()
    run_fingerprint=fingerprint(manifest)
    state_path=core.OUTPUT/'run_state.json'
    if state_path.exists():
        existing=json.loads(state_path.read_text(encoding='utf-8'))
        if existing.get('fingerprint')!=run_fingerprint:
            raise RuntimeError('Scientific inputs/settings changed; preserve this run and select a new output directory.')
        if existing.get('status')=='complete':
            from pdr_final_outputs import persist_ndvi_mask
            persist_ndvi_mask(core.OUTPUT,CACHE_ROOT,manifest,run_fingerprint)
            print('Validated existing complete PDR run; predictions and run state were preserved.')
            return
    provenance=OUTPUT_ROOT/'provenance';provenance.mkdir(exist_ok=True)
    for src in [CORE,PROJECT/'reconstruction/hdrf/model.py',Path(__file__),
                NATIVE_REFERENCE_HELPER,Path(__file__).with_name('pdr_equivalence.py'),
                Path(__file__).with_name('pdr_final_outputs.py'),Path(__file__).with_name('history_compat.py')]:
        dest=provenance/src.name
        if not dest.exists():shutil.copy2(src,dest)
    if not (provenance/'PDR_definition.json').exists():
        (provenance/'PDR_definition.json').write_text(json.dumps({'display_name':'PDR','definition':'Point-wise Directional Reconstruction',
        'reference_config':'PDR','spec':get_spec('PDR'),'preserved_historical_root':str(SOURCE_ROOT),
        'input_manifest':str(manifest_path),'keep_cache':KEEP_CACHE},indent=2),encoding='utf-8')
    core.main()
    state=core.OUTPUT/'run_state.json';data=json.loads(state.read_text(encoding='utf-8'))
    if data['fingerprint']!=run_fingerprint or data['status']!='complete':
        raise RuntimeError('Completed run does not match the captured configured scientific identity.')
    from pdr_final_outputs import persist_ndvi_mask
    mask_proof=persist_ndvi_mask(core.OUTPUT,CACHE_ROOT,manifest,run_fingerprint)
    if not KEEP_CACHE and not DEFER_CACHE_CLEANUP and CACHE_ROOT.exists():
        cache_path=CACHE_ROOT.resolve()
        cache_base=hpf_paths.CACHE_ROOT.resolve()
        if not cache_path.is_relative_to(cache_base) or cache_path==cache_base or cache_path.name!='lovo':
            raise RuntimeError('Refusing cleanup outside the explicitly owned PDR LOVO cache.')
        shutil.rmtree(cache_path)
    data.update(keep_cache=KEEP_CACHE,defer_cache_cleanup=DEFER_CACHE_CLEANUP,
                final_point_ndvi_mask=str(core.OUTPUT/'point_ndvi_valid.npy'),
                final_point_ndvi_mask_count=mask_proof['n_valid'])
    data['note']='PDR uses fourteen shared geometry terms and robust same-point directional residuals; 164 physical bands jointly determine local robustness.'
    core.atomic_json(state,data)
    print('PDR full-point prediction and summary complete.',flush=True)

if __name__=='__main__':main()
