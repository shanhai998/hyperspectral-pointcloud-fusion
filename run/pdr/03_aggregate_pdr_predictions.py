"""Aggregate current full-point LOVO predictions, without refitting or reusing legacy voxels.

Standalone settings below. Final paired arrays, metrics and provenance are retained.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hpf_paths

import json, csv, time, os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='2'
import numpy as np

CODE_ROOT = hpf_paths.CODE_ROOT
DATA = (hpf_paths.RESULTS_ROOT / 'pdr/1ha')
OUTPUT = hpf_paths.MULTISCALE_ROOT
KEEP_CACHE = False
SCALES = {'0p25m': .25, '0p5m': .5, '1m': 1., '2m': 2.}
BANDS = ['R450','R550','R650','R670','R786','R850','R1002']
EXPECTED_FINGERPRINT = hpf_paths.RUN_FINGERPRINT


def ndvi(a):
    red, nir = np.maximum(a[:,3],0), np.maximum(a[:,5],0)
    out = np.full(len(a),np.nan)
    np.divide(nir-red,nir+red,out=out,where=nir+red>0)
    return out


def sufficient(a,b,mask=None):
    good = np.isfinite(a)&np.isfinite(b)
    if mask is not None: good &= mask
    a,b = a[good],b[good]
    err=b-a
    return np.array([len(a),a.sum(),np.dot(a,a),np.dot(err,err),np.abs(err).sum(),err.sum(),b.sum(),np.dot(b,b),np.dot(a,b)],float)


def finish(s):
    n,sy,sy2,sse,sae,se,sp,sp2,syp=s
    sst=sy2-sy*sy/n
    return {'n':int(n),'R2':float(1-sse/sst),'RMSE':float(np.sqrt(sse/n)),
            'MAE':float(sae/n),'bias':float(se/n),'mean_obs':float(sy/n),
            'slope':float((syp-sy*sp/n)/sst),'observed_variance':float(sst/n)}


def main():
    started=time.monotonic()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((DATA/'observations/manifest.json').read_text(encoding='utf-8'))
    state=json.loads((DATA/'lovo/run_state.json').read_text(encoding='utf-8'))
    assert state['status']=='complete'
    assert state['fingerprint']==EXPECTED_FINGERPRINT
    assert state['model']['name']=='PDR' and len(state['model']['terms'])==14
    definition=json.loads((DATA/'provenance/PDR_definition.json').read_text(encoding='utf-8'))
    assert definition['display_name']=='PDR' and len(definition['spec']['terms'])==14
    scale=manifest['scales']['s0.01']
    meta=json.loads(Path(scale['metadata_path']).read_text(encoding='utf-8'))
    assert meta['band_names']==BANDS
    selected=[manifest['band_names'].index(b) for b in BANDS]
    with np.load(scale['units_npz']) as z:
        x,y,npoints=z['x'],z['y'],z['n_points']
    assert np.all(npoints==1) and len(x)==5254944
    with np.load(DATA/'lovo/raster_1m_pairs.npz') as z:
        origin=z['origin_xy']; ref_scene=z['scene'];ref_count=z['points_per_pair']
        ref_ix,ref_iy=z['cell_ix'],z['cell_iy']
        ref_y=z['observed'][:,selected].copy();ref_p=z['predicted'][:,selected].copy()
    assert np.array_equal(origin,meta['prepare']['tile_origin_xy'])
    # Match the existing summary's coordinate arithmetic and origin exactly.
    dx=x-float(origin[0]);dy=y-float(origin[1])
    grids={}
    for name,size in SCALES.items():
        ix=np.floor(dx/size).astype(np.int32);iy=np.floor(dy/size).astype(np.int32)
        stride=int(iy.max())+1
        unique,inverse=np.unique(ix.astype(np.int64)*stride+iy,return_inverse=True)
        grids[name]={'cell':inverse.astype(np.int32),'ix':(unique//stride).astype(np.int32),
                     'iy':(unique%stride).astype(np.int32),'n':len(unique)}
    unit,scene,src,valid,pred,ndvi_valid=[np.load(DATA/'lovo'/name,mmap_mode='r') for name in
        ['point_unit.npy','point_scene.npy','point_source_row.npy','point_valid.npy','point_predicted.npy','point_ndvi_valid.npy']]
    bounds=np.searchsorted(scene,np.arange(61))
    pieces={name:{key:[] for key in ['observed','predicted','count','scene','cell_ix','cell_iy']} for name in SCALES}
    point_stats=np.zeros((8,9))
    validation=[]
    n_total=0
    for k,entry in enumerate(scale['scenes']):
        ids=np.arange(bounds[k],bounds[k+1]);ids=ids[valid[ids]]
        uid=unit[ids];source_rows=src[ids]
        with np.load(entry['geometry_npz']) as z:
            assert np.array_equal(z['unit'][source_rows],uid)
            observed=z['vals'][source_rows].astype(np.float64)
        predicted=pred[np.ix_(ids,selected)].astype(np.float64)
        assert np.all(np.isfinite(observed)) and np.all(np.isfinite(predicted))
        # Check the source's original-band reuse across every retained scene.
        full_y=np.load(entry['values_npy'],mmap_mode='r')
        take=np.linspace(0,len(ids)-1,min(1024,len(ids)),dtype=int)
        reused_diff=float(np.max(np.abs(observed[take]-full_y[np.ix_(source_rows[take],selected)])))
        assert reused_diff==0
        for b in range(7):point_stats[b]+=sufficient(observed[:,b],predicted[:,b])
        point_stats[7]+=sufficient(ndvi(observed),ndvi(predicted),ndvi_valid[ids])
        current={}
        for name,size in SCALES.items():
            grid=grids[name];cell=grid['cell'][uid];n=grid['n']
            count=np.bincount(cell,minlength=n);keep=count>0;den=count[keep]
            yy=np.column_stack([np.bincount(cell,weights=observed[:,b],minlength=n)[keep]/den for b in range(7)])
            pp=np.column_stack([np.bincount(cell,weights=predicted[:,b],minlength=n)[keep]/den for b in range(7)])
            values={'observed':yy,'predicted':pp,'count':den.astype(np.int32),
                    'scene':np.full(len(den),k,np.int16),'cell_ix':grid['ix'][keep],'cell_iy':grid['iy'][keep]}
            for key,a in values.items(): pieces[name][key].append(a)
            current[name]=values
        one=current['1m'];match=ref_scene==k
        assert np.array_equal(one['count'],ref_count[match])
        assert np.array_equal(one['cell_ix'],ref_ix[match]) and np.array_equal(one['cell_iy'],ref_iy[match])
        err_y=float(np.max(np.abs(one['observed']-ref_y[match])))
        err_p=float(np.max(np.abs(one['predicted']-ref_p[match])))
        assert err_y<1e-11 and err_p<1e-11
        # Independently merge saved 1 m cell means using their point counts.
        ix2=ref_ix[match]//2;iy2=ref_iy[match]//2;stride=int(iy2.max())+1
        key,inv=np.unique(ix2*stride+iy2,return_inverse=True)
        counts=np.bincount(inv,weights=ref_count[match]).astype(np.int32)
        merged=[np.column_stack([np.bincount(inv,weights=a[match,b]*ref_count[match])/counts for b in range(7)]) for a in [ref_y,ref_p]]
        two=current['2m']
        assert np.array_equal(two['count'],counts)
        assert np.array_equal(two['cell_ix'],key//stride) and np.array_equal(two['cell_iy'],key%stride)
        two_delta=max(float(np.max(np.abs(merged[0]-two['observed']))),float(np.max(np.abs(merged[1]-two['predicted']))))
        assert two_delta<1e-11
        validation.append({'scene_id':entry['scene_id'],'point_pairs':len(ids),'original_band_reuse_max_diff':reused_diff,
                           'one_m_count_and_cells_equal':True,'one_m_observed_max_diff':err_y,'one_m_predicted_max_diff':err_p,
                           'two_m_weighted_one_m_merge_max_diff':two_delta})
        n_total+=len(ids)
        print(f'{k+1:02}/60 {entry["scene_id"]}: {len(ids):,} points; cumulative {n_total:,}; {time.monotonic()-started:.1f}s',flush=True)
    assert n_total==state['n_point_pairs']==118687309
    with (DATA/'lovo/per_band_metrics.csv').open(encoding='utf-8-sig') as f:
        reference={(r['scale'],r['band']):r for r in csv.DictReader(f)}
    result={'run_fingerprint':state['fingerprint'],'status':'complete','source_manifest':str(DATA/'observations/manifest.json'),
            'point_pairs':n_total,'n_scenes':60,'bands':BANDS,'scales_m':SCALES,'origin_xy':origin.tolist(),
            'definition':'The same eligible full-spectrum point-scene predictions are averaged in scene-specific horizontal grid cells. No model is refitted. Each non-empty cell-scene pair is weighted equally for metrics. All points sharing x/y support are included regardless of height.',
            'ndvi':'Clip mean R670 and R850 separately at zero, then (R850-R670)/(R850+R670); zero denominator is excluded.',
            'point_support':'One deduplicated LiDAR point per unit, not a native 0.25 m voxel.',
            'selected_bands_from_full_spectrum':'Original seven-band observation values are reused exactly in the 164-band source; verified 1024 source rows per scene and full-scene 1 m aggregates.',
            'metrics':[],'validation':validation,'keep_cache':KEEP_CACHE,
            'sufficient_statistics_fields':['n','sum_observed','sum_observed_squared','sum_squared_error','sum_absolute_error','sum_error','sum_predicted','sum_predicted_squared','sum_observed_predicted'],
            'sufficient_statistics':[]}
    for b,name in enumerate(BANDS+['NDVI']):
        m=finish(point_stats[b]);s=reference[('point',name)]
        assert m['n']==int(s['n'])
        for key in ['R2','RMSE','MAE','bias']:
            assert np.isclose(m[key],float(s[key]),rtol=1e-8,atol=1e-9),(name,key,m[key],s[key])
        result['metrics'].append({'scale':'point','band':name,**m})
        result['sufficient_statistics'].append({'scale':'point','band':name,'values':point_stats[b].tolist()})
    for name,size in SCALES.items():
        arrays={key:np.concatenate(vals) for key,vals in pieces[name].items()}
        arrays.update({'bands':np.array(BANDS),'origin_xy':origin,'cell_size_m':np.array(size),'run_fingerprint':np.array(state['fingerprint'])})
        path=OUTPUT/f'aggregate_{name}.npz'
        # Uncompressed final arrays avoid repeated CPU decompression in figure generation.
        np.savez(path,**arrays)
        for b,band in enumerate(BANDS+['NDVI']):
            yy=arrays['observed'][:,b] if b<7 else ndvi(arrays['observed'])
            pp=arrays['predicted'][:,b] if b<7 else ndvi(arrays['predicted'])
            sums=sufficient(yy,pp)
            m=finish(sums)
            if name=='1m':
                s=reference[('1m',band)];assert m['n']==int(s['n'])
                for key in ['R2','RMSE','MAE','bias']:assert np.isclose(m[key],float(s[key]),rtol=1e-8,atol=1e-9)
            result['metrics'].append({'scale':name,'cell_size_m':size,'band':band,**m})
            result['sufficient_statistics'].append({'scale':name,'band':band,'values':sums.tolist()})
        print(f'Saved {path.name}: {len(arrays["count"]):,} grid-scene pairs.',flush=True)
        del arrays
    result['runtime_s']=time.monotonic()-started
    (OUTPUT/'multiscale_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUTPUT/'multiscale_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['scale','cell_size_m','band','n','R2','RMSE','MAE','bias','mean_obs','slope','observed_variance']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result['metrics'])
    print('PASS: all-scene 1 m equality, weighted 2 m equivalence, and current point metrics.',flush=True)


if __name__=='__main__':main()
