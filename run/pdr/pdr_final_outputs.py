"""Persist final NDVI eligibility before deleting temporary isotropic arrays.

This changes exported artifacts only. The estimator and its fingerprinted
numerical functions remain unchanged.
"""
from pathlib import Path
import csv,hashlib,json
import numpy as np


def ndvi_finite(pair):
    pair=np.maximum(np.asarray(pair,dtype=np.float64),0.)
    den=pair[:,0]+pair[:,1]
    return np.isfinite(pair).all(1)&np.isfinite(den)&(den>0)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)


def persist_ndvi_mask(output,cache,manifest,fingerprint,chunk_rows=250_000):
    output,cache=Path(output),Path(cache)
    state=json.loads((output/'run_state.json').read_text(encoding='utf-8'))
    if state['status']!='complete' or state['fingerprint']!=fingerprint:
        raise ValueError('Final NDVI export requires this complete PDR run.')
    with (output/'per_band_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        expected=int(next(row['n'] for row in csv.DictReader(f) if row['scale']=='point' and row['band']=='NDVI'))
    valid=np.load(output/'point_valid.npy',mmap_mode='r')
    path=output/'point_ndvi_valid.npy';meta_path=output/'point_ndvi_valid.provenance.json'
    if path.exists():
        if meta_path.exists():
            proof=json.loads(meta_path.read_text(encoding='utf-8'))
            if proof['run_fingerprint']!=fingerprint:raise ValueError('Existing NDVI mask belongs to another run; preserved.')
        else:
            density_path=output.parent/'plot_resources/density/full_spectrum_density.json'
            if not density_path.exists():raise ValueError('Existing NDVI mask has no fingerprint provenance; preserved for inspection.')
            density=json.loads(density_path.read_text(encoding='utf-8'))
            if density['input_fingerprint']!=fingerprint:raise ValueError('Density-derived NDVI mask has a different run fingerprint.')
            proof={'run_fingerprint':fingerprint,'method':'adopted from complete density preparation with checked full-pair counts'}
        mask=np.load(path,mmap_mode='r')
        if mask.shape!=valid.shape or mask.dtype!=np.dtype(bool):raise ValueError('Existing NDVI mask shape/type differs.')
        count=0
        for start in range(0,len(mask),chunk_rows):
            a=mask[start:start+chunk_rows];v=valid[start:start+chunk_rows]
            if np.any(a&~v):raise ValueError('NDVI mask includes a point outside point_valid.')
            count+=int(a.sum())
        if count!=expected:raise ValueError(f'Existing NDVI mask count differs: {count} != {expected}')
        checksum=digest(path)
        if proof.get('mask_sha256',checksum)!=checksum:raise ValueError('NDVI mask checksum differs from its provenance.')
        proof.update(n_valid=count,n_observations=len(valid),dtype='bool',mask_sha256=checksum)
        atomic_json(meta_path,proof)
        return proof
    names=manifest['band_names'];bands=[names.index('R670'),names.index('R850')]
    sources=[cache/'observed.npy',output/'point_predicted.npy',cache/'isotropic.npy']
    if not all(p.exists() for p in sources):
        raise FileNotFoundError('Final NDVI mask is absent and its temporary observed/isotropic arrays are unavailable. Preserve this output and rebuild into a new PDR output/cache root.')
    arrays=[np.load(p,mmap_mode='r') for p in sources]
    if any(a.shape!=(len(valid),len(names)) for a in arrays):raise ValueError('Final NDVI source shapes differ.')
    temporary=path.with_name('point_ndvi_valid.partial.npy')
    mask=np.lib.format.open_memmap(temporary,mode='w+',dtype=bool,shape=valid.shape)
    count=0
    for start in range(0,len(valid),chunk_rows):
        stop=min(start+chunk_rows,len(valid));good=np.asarray(valid[start:stop]).copy()
        for array in arrays:good&=ndvi_finite(array[start:stop][:,bands])
        mask[start:stop]=good;count+=int(good.sum())
    mask.flush();mask._mmap.close();del mask
    for array in arrays:array._mmap.close()
    valid._mmap.close()
    if count!=expected:raise ValueError(f'NDVI export differs from full-spectrum metrics: {count} != {expected}; partial file retained.')
    temporary.replace(path)
    proof={'run_fingerprint':fingerprint,'method':'point_valid and finite NDVI in observed, predicted, and same-fold isotropic spectra; clip red/NIR at zero before division',
           'n_valid':count,'n_observations':state['n_observations'],'dtype':'bool','mask_sha256':digest(path),
           'source_arrays':[str(p) for p in sources],'red_band':'R670','nir_band':'R850'}
    atomic_json(meta_path,proof)
    return proof
