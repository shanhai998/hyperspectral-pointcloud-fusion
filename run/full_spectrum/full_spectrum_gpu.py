"""CUDA implementation of hpf_v1 apply_local; same estimator and precision.

No spectral batching, mixed precision, TF32, coordinate jitter, or parameter
changes. CPU argpartition preserves the reference nearest-neighbour selection.
Unsupported optional modes fail explicitly. Validate against the reference on
real full-spectrum histories before using this accelerator for a production run.
"""
from __future__ import annotations
import numpy as np
# Load the environment's Intel/OpenBLAS runtime before PyTorch configures its
# OpenMP pool, avoiding duplicate libiomp5 initialization on this Windows host.
_blas_warmup = np.ones((2, 2)) @ np.ones((2, 2))
import torch

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEVICE = 'cuda:0'


def available():
    if not torch.cuda.is_available():
        return False
    try:
        (torch.ones(1, device=DEVICE) + 1).cpu()
        return True
    except RuntimeError:
        return False


def tensor(a, dtype=None):
    if isinstance(a, torch.Tensor):
        return a.to(device=DEVICE, dtype=dtype) if dtype is not None else a.to(device=DEVICE)
    return torch.as_tensor(np.asarray(a), device=DEVICE, dtype=dtype)


def band_param(a, bands):
    a = np.asarray(a, np.float64).ravel()
    return np.full(bands, a[0]) if len(a) == 1 else a


@torch.no_grad()
def apply_local(pb, Yk, fit_, ang, ww, has, Vtr, params, irr_t=None,
                Gtr=None, g_t=None, Dtr=None, d_t=None, _return_tensor=False):
    if params.get('pool', 0):
        raise ValueError('Spectral pooling is not implemented by the CUDA accelerator.')
    n, K, B = Yk.shape
    ht = tensor(has, torch.bool)
    yt, ft = tensor(Yk), tensor(fit_)
    wt = tensor(ww)
    base = tensor(pb)
    if params.get('additive'):
        rho = torch.where(ht[:, :, None], yt-ft, 0).float()
        nug = None
    else:
        rho = torch.where(ht[:, :, None], yt / torch.where(ft.abs() > 1e-9, ft, float('nan')) - 1, 0)
        lo, hi = params.get('clip', (-1., 3.))
        rho = torch.nan_to_num(rho.clamp(lo, hi), nan=0.).float()
        clev, ckr = params.get('robust_level'), params.get('robust')
        nug = None
        if clev or ckr:
            a = torch.sort(torch.where(ht[:, :, None], rho.abs(), float('inf')), dim=1).values
            count = ht.sum(1)
            low = ((count-1)//2).clamp(0, K-1)
            high = (count//2).clamp(0, K-1)
            row = torch.arange(n, device=DEVICE)
            med = .5*(a[row, low]+a[row, high])
            floor = float(params.get('robust_floor', .02))
            med = torch.where((count > 0)[:, None] & torch.isfinite(med), med, floor)
            sc = (1.4826*med).clamp_min(floor).float()
            if clev:
                rd, sd = rho.double(), sc.double()
                wv = torch.where(ht, wt, 0).double()[:, :, None]
                mu = torch.zeros((n, B), dtype=torch.float64, device=DEVICE)
                for _ in range(4):
                    r = (rd-mu[:, None, :])/sd[:, None, :]
                    hw = (float(clev)/r.abs().clamp_min(1e-9)).clamp_max(1.)
                    numerator = (wv*hw*rd).sum(1)
                    denominator = (wv*hw).sum(1)
                    mu = torch.where(denominator > 1e-12, numerator/denominator.clamp_min(1e-12), 0)
                # 1+rho is float32 in the reference before division by float64 mu.
                rho = torch.where(ht[:, :, None], (1+rho)/(1+mu[:, None, :])-1, 0).float()
                base = base*(1+mu)
            if ckr:
                sk = ((rho/sc[:, None, :])**2).mean(2).sqrt()
                nug = torch.where(ht, ((sk/float(ckr))**2).clamp_min(1.), 1.).float()
    d2 = np.asarray(ang, np.float32)**2
    ratio = float(params.get('phase_ratio', 1.))
    phase = abs(ratio-1) > 1e-9 and Gtr is not None and g_t is not None
    if phase:
        d2 = np.maximum(d2+np.float32(ratio*ratio-1)*(np.asarray(g_t, np.float32)[:, None]-Gtr)**2, 0.)
    if params.get('method', 'kernel') == 'kernel':
        th = np.radians(band_param(params.get('theta0_deg', 7.5), B))
        lam = band_param(params.get('lambda', .25), B)
        w = wt if nug is None else wt/nug
        dist = tensor(d2)
        result = torch.empty((n, B), dtype=torch.float32, device=DEVICE)
        for theta in np.unique(th):
            bands = np.flatnonzero(th == theta)
            ids = tensor(bands, torch.int64)
            kw = torch.where(ht, torch.exp(-dist/np.float32(2*theta**2))*w, 0).float()
            numerator = torch.einsum('nk,nkb->nb', kw, rho[:, :, ids])
            den = kw.sum(1)[:, None]+tensor(lam[bands])[None, :]
            result[:, ids] = torch.where(den > 1e-12, numerator/den.clamp_min(1e-12), 0).float()
    else:
        m = min(int(params.get('m_nearest', 12)), K)
        idx = np.argpartition(np.where(has, d2, np.inf), m-1, axis=1)[:, :m]
        ids = tensor(idx, torch.int64)
        rows = torch.arange(n, device=DEVICE)[:, None]
        hs = ht[rows, ids]
        dt2 = torch.where(hs, tensor(d2)[rows, ids].double(), 0.)
        wsel = wt[rows, ids].double()
        vs = tensor(Vtr)[rows, ids].double()
        rs = rho[rows, ids].double()
        dj2 = torch.einsum('nmd,npd->nmp', vs, vs).clamp(-1, 1).acos()**2
        if phase:
            gs = tensor(Gtr)[rows, ids].double()
            dj2 = (dj2+(ratio*ratio-1)*(gs[:, :, None]-gs[:, None, :])**2).clamp_min(0)
        def covariance(distance, tc):
            cov = params.get('cov', 'gauss')
            if cov == 'exp':
                return torch.exp(-distance.sqrt()/tc)
            if cov == 'm32':
                z = (3*distance).sqrt()/tc
                return (1+z)*torch.exp(-z)
            return torch.exp(-distance/(2*tc*tc))
        driftC = driftc = None
        tau = params.get('drift_tau')
        if Dtr is not None and d_t is not None and tau is not None:
            dd, target = tensor(Dtr).double(), tensor(d_t).double()
            tau2 = np.asarray(tau, np.float64).ravel()**2
            tau2 = np.full(Dtr.shape[2], tau2[0]) if len(tau2) == 1 else tau2
            wv = torch.where(ht, wt, 0).double()
            fbar = torch.einsum('nk,nkp->np', wv, dd)/wv.sum(1).clamp_min(1e-12)[:, None]
            fs = torch.where(hs[:, :, None], dd[rows, ids]-fbar[:, None, :], 0.)
            driftC = torch.einsum('nmp,nlp,p->nml', fs, fs, tensor(tau2))
            driftc = torch.einsum('nmp,np,p->nm', fs, target-fbar, tensor(tau2))
        power = float(params.get('w_power', 1.))
        wfac = (wsel/float(params.get('w_ref', .6))).clamp_min(1e-3)**power if power else torch.ones_like(wsel)
        if nug is not None:
            wfac = wfac/nug[rows, ids].double()
        eye = torch.eye(m, dtype=torch.float64, device=DEVICE)[None]
        groups = {}
        th = np.radians(band_param(params.get('theta0_deg', 8.), B))
        eta = band_param(params.get('nugget', 1.), B)
        for b in range(B):
            groups.setdefault((float(th[b]), float(eta[b])), []).append(b)
        result = torch.zeros((n, B), dtype=torch.float32, device=DEVICE)
        for (tc, et), bands in groups.items():
            c, ct = covariance(dj2, tc), covariance(dt2, tc)
            if driftC is not None:
                c, ct = c+driftC, ct+driftc
            c = c+eye*(et/wfac.clamp_min(1e-6))[:, :, None]
            missing = ~hs
            c = torch.where(missing[:, :, None] | missing[:, None, :], 0., c)+eye*missing[:, :, None]
            ct = torch.where(hs, ct, 0.)
            alpha = torch.linalg.solve(c, ct[:, :, None])[:, :, 0]
            bidx = tensor(bands, torch.int64)
            result[:, bidx] = torch.einsum('nm,nmb->nb', alpha, rs[:, :, bidx]).float()
    if params.get('additive'):
        output = base+result/(tensor(irr_t) if irr_t is not None else 1.)
    else:
        output = base*(1+result)
    return output if _return_tensor else output.cpu().numpy()


@torch.no_grad()
def predict_history(Y, X, W, V, has, beta, spec, min_train=3, target_chunk=2048):
    """GLU bounded-history predictor with all wide arithmetic resident on CUDA.

    Targets are batched across withheld scenes. Each target has its own beta
    fitted without the whole target scene, and its own training-only point mean.
    CPU float32 angles retain the reference NumPy neighbour-selection semantics.
    """
    if spec['form'] != 'linear' or spec.get('irradiance') or spec.get('strata') or spec.get('modifiers'):
        raise ValueError('Full-history CUDA path requires unmodified linear GLU.')
    U,K,B=Y.shape
    ty,tx,tw,tv=tensor(Y),tensor(X),tensor(W),tensor(V)
    yd,xd,wd=ty.double(),tx.double(),tw.double()
    sw=wd.sum(1)
    sx=torch.einsum('uk,ukq->uq',wd,xd)
    sy=torch.einsum('uk,ukb->ub',wd,yd)
    tb=tensor(beta,torch.float64)
    P=torch.full((U,K,B),float('nan'),dtype=torch.float32,device=DEVICE)
    I=torch.full_like(P,float('nan'))
    nt=np.zeros((U,K),np.int16)
    counts=has.sum(1)[:,None]-has
    valid=has & (counts>=min_train) & ((W.astype(float).sum(1)[:,None]-W)>1e-12)
    uu,kk=np.nonzero(valid)
    nt[uu,kk]=counts[uu,kk]
    for start in range(0,len(uu),target_chunk):
        un,kn=uu[start:start+target_chunk],kk[start:start+target_chunk]
        u,k=tensor(un,torch.int64),tensor(kn,torch.int64)
        rows=torch.arange(len(un),device=DEVICE)
        weight=wd[u,k]
        denom=sw[u]-weight
        xb=(sx[u]-weight[:,None]*xd[u,k])/denom[:,None]
        yb=(sy[u]-weight[:,None]*yd[u,k])/denom[:,None]
        pr=(yb*(1+torch.einsum('nq,nbq->nb',xd[u,k]-xb,tb[k]))).float()
        if not spec.get('angular_residual'):
            P[u,k]=pr
            I[u,k]=yb.float()
            continue
        ht=has[un].copy()
        ht[np.arange(len(un)),kn]=False
        w=torch.where(tensor(ht,torch.bool),tw[u],0).float()
        y,x,v=ty[u],tx[u],tv[u]
        swt=w.sum(1).clamp_min(1e-12)
        ybar=torch.einsum('nk,nkb->nb',w,y)/swt[:,None]
        xbar=torch.einsum('nk,nkq->nq',w,x)/swt[:,None]
        change=torch.einsum('nkq,nbq->nkb',x-xbar[:,None,:],tb[k].float())
        fit=ybar[:,None,:]*(1+change)
        # Reference angle calculation on original float32 unit vectors.
        ang=np.arccos(np.clip(np.einsum('nd,nkd->nk',V[un,kn],V[un]),-1,1)).astype(np.float32)
        corrected=apply_local(pr.double(),y,fit,ang,w,ht,v,spec['angular_residual'],_return_tensor=True)
        finite=torch.isfinite(corrected).all(1)
        P[u,k]=torch.where(finite[:,None],corrected,pr).float()
        I[u,k]=yb.float()
    return P.cpu().numpy(),I.cpu().numpy(),nt


@torch.no_grad()
def global_contribution(Y,X,W):
    """Float64 full-frame global normal equations; no model approximation."""
    y,x,w=tensor(Y,torch.float64),tensor(X,torch.float64),tensor(W,torch.float64)
    U,K,B=Y.shape
    q=X.shape[2]
    if q == 0:
        return np.zeros((K,B,0,0),np.float64),np.zeros((K,B,0),np.float64)
    sw=w.sum(1)
    sx=torch.einsum('uk,ukq->uq',w,x)
    sy=torch.einsum('uk,ukb->ub',w,y)
    sxx=torch.einsum('uk,ukq,ukr->uqr',w,x,x)
    sxy=torch.einsum('uk,ukq,ukb->uqb',w,x,y)
    G=torch.zeros((K,B,q,q),dtype=torch.float64,device=DEVICE)
    h=torch.zeros((K,B,q),dtype=torch.float64,device=DEVICE)
    for k in range(K):
        wk,xk,yk=w[:,k],x[:,k],y[:,k]
        sw1=sw-wk
        sx1=sx-wk[:,None]*xk
        sy1=sy-wk[:,None]*yk
        denom=sw1.clamp_min(1e-300)
        xb,yb=sx1/denom[:,None],sy1/denom[:,None]
        xx=sxx-wk[:,None,None]*xk[:,:,None]*xk[:,None,:]-sx1[:,:,None]*xb[:,None,:]
        xy=sxy-wk[:,None,None]*xk[:,:,None]*yk[:,None,:]-sx1[:,:,None]*yb[:,None,:]
        xx=torch.where((sw1>0)[:,None,None],xx,0.)
        xy=torch.where((sw1>0)[:,None,None],xy,0.)
        G[k]=((yb*yb).T@xx.reshape(U,q*q)).reshape(B,q,q)
        h[k]=torch.einsum('ub,uqb->bq',yb,xy)
    return G.cpu().numpy(),h.cpu().numpy()
