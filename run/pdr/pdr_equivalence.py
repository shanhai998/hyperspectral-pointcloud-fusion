"""Independent native CPU versus active optimized backend equivalence check.

The MKL native process preserves the existing degenerate-block global fallback.
OpenBLAS may throw on its NaN covariance before that fallback can run. This
bridge changes only verification process isolation, never numerical equations.
"""
from pathlib import Path
import hashlib,json,os,subprocess
import numpy as np


def install(core, project, native_python, helper_path):
    project=Path(project);native_python=Path(native_python);helper_path=Path(helper_path)
    if not native_python.is_file() or not helper_path.is_file():
        raise FileNotFoundError('Native CPU verification runtime/helper is missing.')

    def verify_small(data,spec,tolerance=2e-6):
        M=core.M
        reference=M.get_spec('PDR')
        scientific=lambda s:{k:v for k,v in s.items() if k not in ('name','desc','global_model')}
        if scientific(spec)!=scientific(reference):
            raise AssertionError('Independent reference requires exact PDR configuration.')
        X=M.design(data.cols,spec,data.units,data.meta['_sza'],data.meta['_saa']).astype(np.float32)
        R=M.dense_index(data)
        folder=Path(core.CACHE_ROOT)/'verification';folder.mkdir(parents=True,exist_ok=True)
        sample_path=folder/'sample.npz';reference_path=folder/'reference.npz'
        np.savez(sample_path,**{k:data.cols[k] for k in ('k','unit','y','w','vx','vy','vz')},X=X,
                 n_units=R.shape[0],scenes=json.dumps(data.scenes),band_names=json.dumps(data.meta['band_names']),
                 scientific_config=json.dumps(scientific(spec),sort_keys=True),min_train=core.MIN_TRAIN_VIEWS)
        sample_sha=hashlib.sha256(sample_path.read_bytes()).hexdigest()
        env=dict(os.environ,HPF_VERIFY_PROJECT=str(project),HPF_VERIFY_INPUT=str(sample_path),HPF_VERIFY_OUTPUT=str(reference_path),
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        subprocess.run([str(native_python),str(helper_path)],env=env,check=True)
        with np.load(reference_path) as archive:
            ref={name:archive[name] for name in archive.files}
        if str(ref['sample_sha256'])!=sample_sha:
            raise AssertionError('Independent native reference sample hash mismatch.')
        M.interp_residuals=core.joint_band_kriging;M.apply_local=core.BACKEND_APPLY_LOCAL
        V=np.column_stack([data[c] for c in ('vx','vy','vz')]).astype(np.float32)
        Y,xx,ww,vv,has=core.unit_history(R,data['y'],X,data['w'],V)
        G,h=core.global_contribution(Y,xx,ww)
        beta=np.stack([M._solve(G[k],h[k],spec['ridge_rel']) for k in range(len(data.scenes))])
        p,i,nt=core.predict_history(Y,xx,ww,vv,has,beta,spec)
        test=np.full_like(ref['pred'],np.nan);test_iso=np.full_like(test,np.nan)
        test[R[has]],test_iso[R[has]]=p[has],i[has]
        if not np.allclose(test,ref['pred'],rtol=tolerance,atol=2e-8,equal_nan=True):
            raise AssertionError(f'Prediction equivalence failed; max delta={np.nanmax(abs(test-ref["pred"]))}')
        if not np.allclose(test_iso,ref['iso'],rtol=tolerance,atol=2e-8,equal_nan=True):
            raise AssertionError('Isotropic baseline equivalence failed.')
        report={'n_real_points':int(R.shape[0]),'n_observations':int(data.n),'n_bands':int(data['y'].shape[1]),
                'max_abs_prediction_difference':float(np.nanmax(abs(test-ref['pred']))),
                'max_abs_global_beta_difference':float(np.nanmax(abs(beta-ref['beta']))),
                'rtol':tolerance,'atol':2e-8,'reference_mode':'independent unmodified native CPU PDR in MKL runtime',
                'reference_python':str(ref['python']),'reference_numpy':str(ref['numpy']),
                'reference_file_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                'reference_sample_sha256':sample_sha,'prediction_pass':True,'iso_pass':True,
                'cpu_reference_helper_sha256':hashlib.sha256(helper_path.read_bytes()).hexdigest(),
                'model_source_sha256':hashlib.sha256((project/'reconstruction/hdrf/model.py').read_bytes()).hexdigest(),
                'model':spec['name'],'reference_config':'PDR','n_terms':len(spec['terms']),
                'optimized_module':core.predict_history.__module__}
        if Path(core.INPUT_MANIFEST).is_file():
            manifest=json.loads(Path(core.INPUT_MANIFEST).read_text(encoding='utf-8'))
            report['fingerprint']=core.fingerprint(manifest)
        return report
    core.verify_small=verify_small
