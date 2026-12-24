"""Reconstruct latent effects and compute joint contrasts in manuscript units."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, betaincinv
from scipy.stats import jf_skew_t

from dmd_1x.pipeline.dataset import sha
from . import sampling, model
from .model import BETA, SKEW, LOGNORMAL, GROUP
from .sampling import archive, save, effects, ROOT

CONTRASTS = np.array([[-1,0,1,0],[0,-1,0,1],[-1,1,0,0],[0,0,-1,1],[1,-1,-1,1]])
CELLS = ['WT EOM', 'WT TA', 'DMD EOM', 'DMD TA']


def population_draws(q, data, rng):
    """Sample hypermeans conditional on six pairs and their variance components."""
    u = q[:,:12].reshape(-1,6,2)
    pairs = np.stack((u.mean(-1), u[:,:,1]-u[:,:,0]), axis=-1)
    v = np.exp(2*q[:,12:14])
    mu, sa, sd = data[3:5,:3].T
    a = pairs.mean(axis=1)
    d = pairs[:,3:].mean(axis=1)-pairs[:,:3].mean(axis=1)
    def draw(m, var, centre, prior_var):
        w = prior_var/(prior_var+var)
        return rng.normal(centre+(m-centre)*w,np.sqrt(w*var))
    return effects(draw(a,v/6,mu,sa**2),draw(d,2*v/3,0.,sd**2))


def contrasts(cells):
    result = cells @ CONTRASTS.T
    if not (np.allclose(result[...,4],result[...,1]-result[...,0],rtol=1e-10,atol=1e-11)
            and np.allclose(result[...,4],result[...,3]-result[...,2],rtol=1e-10,atol=1e-11)):
        raise ValueError('Interaction sign or cell order mismatch')
    return result


def weighted(x, w):
    """M1 convention: lower weighted median at half the eligible count."""
    idx = np.argsort(x,axis=1)
    cut = np.argmax(np.cumsum(w[idx],axis=1)*2 >= w.sum(),axis=1)
    return x[np.arange(len(x)),idx[np.arange(len(x)),cut]]


def statistics(x):
    import arviz as az
    low, high = map(float,az.hdi(x.ravel(),hdi_prob=.95))
    pd_pct = 100*float(max(np.mean(x>0),np.mean(x<0)))
    return dict(delta=float(np.median(x)),HDI_low=low, HDI_high=high, pd_percent=pd_pct,
                symbol='*' if low>0 or high<0 else '†' if pd_pct>=90 else 'ns')


def calculate(job, data, frame, q):
    """Conditional field medians reproduce the original target. Also return
    typical-rat medians to distinguish variation among sampled and new rats."""
    rng = np.random.default_rng(job['seed']+200000)
    n_chains,n_draws,n_params = q.shape
    q = q.reshape(-1,n_params)
    chosen = np.arange(len(q))[::n_draws//250]
    family, prof = int(data[0,1]),bool(data[0,2])
    offset = model.inputs.offset(job['metric'])
    eta = population_draws(q,data,rng)
    sd = np.exp(q[:,14:18])
    if family == LOGNORMAL:
        omega = np.exp(q[:,18:22]) if prof else np.zeros_like(sd)
        shift = (sd**2+omega**2)/2
        means = offset + np.exp(eta)
        typical = offset + np.exp(eta-shift)
    elif family == BETA:
        means = expit(eta)
        typical = betaincinv(means*sd, (1-means)*sd,.5)
    else:
        nu = 2+np.exp(q[:,18:22])
        a = 1+nu*expit(q[:,22:26])
        b = 1+nu*expit(-q[:,22:26])
        u = betaincinv(a,b,.5)
        skew_shift = sd*(u-.5)*np.sqrt((nu+2)/(u*(1-u)))
        means = eta + sd*jf_skew_t.mean(a,b)
        typical = eta + skew_shift
    ppc = {}
    out = np.empty_like(eta)
    total_over = total_fraction = 0
    for c,label in enumerate(CELLS):
        subset = frame.loc[frame.cell==c]
        obs = subset.y.to_numpy()
        units = 'i' if prof else 'h'
        index, ids = pd.factorize(subset[units])
        w = np.bincount(index)
        hh = subset.groupby(units,sort=False).h.first().values
        if not (np.all(hh[index]==subset.h.values) and np.all(GROUP[hh]==c)):
            raise ValueError('Unexpected unit indexing')
        s = sd[:,c,None]
        if family == LOGNORMAL:
            z = q[:,hh]-shift[:,c,None]
            if prof:
                # Restore image offsets from their exact conditional given
                # log observations and rat predictor. No plug-in estimates.
                mean_log = np.bincount(index,weights=np.log(obs))/w
                v = omega[:,c,None]**2
                t = s*s / w
                z += v/(v+t)*(mean_log-z)+np.sqrt(v*t/(v+t))*rng.standard_normal(z.shape)
            out[:,c] = offset+np.exp(weighted(z,w))
            rep = np.exp(rng.normal(z[chosen][:,index],s[chosen]))
            if job['metric']=='Area_fraction':
                total_over += int((rep>1).sum())
                total_fraction += rep.size
        elif family == BETA:
            z = q[:,hh] + q[:,22+ids]*np.exp(q[:,18+c,None]) if prof else q[:,hh]
            # With a common concentration within cell, the conditional
            # median is increasing in the predictor. Select the unit first.
            mu = expit(weighted(z,w))
            out[:,c] = betaincinv(mu*sd[:,c],(1-mu)*sd[:,c],.5)
            mu = expit(z[chosen])[:,index]
            rep = rng.beta(mu*s[chosen],(1-mu)*s[chosen])
        else:
            out[:,c] = weighted(q[:,hh],w)+skew_shift[:,c]
            beta = rng.beta(a[chosen,c,None],b[chosen,c,None],size=(len(chosen),len(obs)))
            rep = q[chosen][:,hh[index]] + s[chosen]*(beta-.5)*np.sqrt(
                (nu[chosen,c,None]+2)/(beta*(1-beta)))
        if not np.isfinite(rep).all():
            raise ValueError('Non-finite posterior prediction')
        ppc[label] = {}
        for name,fn in [('mean',np.mean),('sd',np.std),('median',np.median)]:
            observed = float(fn(obs))
            low,mid,high = map(float,np.quantile(fn(rep,axis=1),[.025,.5,.975]))
            corr = offset if name!='sd' else 0
            ppc[label][name]=dict(observed=observed+corr,predicted=[low+corr,mid+corr,high+corr],
                                  mismatch=bool(observed<low or observed>high))
    units = 100 if job['metric']=='Area_fraction' else 1
    arrays = {}
    for key,value in [('median',out),('mean',means),('typical',typical),('link',eta)]:
        v = value.reshape(n_chains,n_draws,4)*(units if key!='link' else 1)
        if not np.isfinite(v).all():
            raise ValueError(f'Invalid posterior {key}')
        arrays[key+'_cell']=v
        arrays[key+'_contrast']=contrasts(v)
    return arrays,ppc,total_over,total_fraction


def diagnostics(arrays,q):
    import arviz as az
    import xarray as xr
    x = dict(theta=q, **{k:v for k,v in arrays.items() if k.endswith('_contrast')})
    ds = xr.Dataset({k:(('chain','draw',k+'_dim'),a) for k,a in x.items()})
    results = {}
    for k,values in [('rhat',az.rhat(ds)),('ess_bulk',az.ess(ds,method='bulk')),
                     ('ess_tail',az.ess(ds,method='tail'))]:
        results[k] = {}
        for key in ds:
            v = np.asarray(values[key])
            if not np.isfinite(v).all():
                raise ValueError(f'Invalid diagnostics: {key}')
            results[k][key] = v.tolist()
    def worst(k,op,contrasts=False):
        return op(op(v) for key,v in results[k].items() if not contrasts or key=='median_contrast')
    summary = {}
    for prefix in ('','median_'):
        for stat,op in [('rhat',max),('ess_bulk',min),('ess_tail',min)]:
            summary[prefix+stat+'_'+op.__name__]=worst(stat,op,bool(prefix))
    return results, summary


@lru_cache(maxsize=1)
def baseline():
    return pd.read_csv(ROOT.parent/'statistics/tables/extended_summary.csv',
                       float_precision='round_trip').set_index('id').to_dict('index')


def summarize(job,source,refresh=False):
    rec = sampling.checkpoint(job,source)
    if not rec:
        raise ValueError(job['id'])
    folder = sampling.path_for(job,source)
    trace = folder/'posterior.npz'
    diag = folder/'diagnostics.json'
    key = sha(Path(__file__))+rec['digest']
    if not refresh and diag.exists() and trace.exists():
        saved = json.loads(diag.read_text())
        if saved['fingerprint']==key and saved['trace_sha256']==sha(trace):
            return saved['rows']
    data,_,info,frame = model.design(job,job['variant'])
    if rec['design']!=info:
        raise ValueError('Data mismatch')
    with np.load(folder/'nuts.npz') as f:
        q = f['theta']
        energy = f['energy']
        bfmi = np.mean(np.diff(energy,axis=1)**2,axis=1)/np.var(energy,axis=1,ddof=1)
    arrays,ppc,over,total = calculate(job,data,frame,q)
    detailed,summary = diagnostics(arrays,q)
    warn = []
    for field,test in [('divergences',rec['divergences']>0),('maxdepth',rec['maxdepth']>0),
                       ('rhat_gt_1.01',summary['rhat_max']>1.01),
                       ('ess_bulk_lt_400',summary['ess_bulk_min']<400),
                       ('ess_tail_lt_400',summary['ess_tail_min']<400),('bfmi_lt_0.3',min(bfmi)<.3)]:
        if test:
            warn.append(field)
    engine_status = 'warn' if warn else 'ok'
    for k in ('mean','median','sd'):
        if any(cell[k]['mismatch'] for cell in ppc.values()):
            warn.append('ppc_'+k+'_mismatch')
    if over:
        warn.append('fraction_above_one')
    if shutil_free(folder)<1e9:
        raise RuntimeError('Insufficient free space')
    archive(trace,**arrays)
    rows=[]
    for i,ident in enumerate(job['ids']+[job['id']+'__interaction']):
        m1 = baseline()[job['ids'][min(i,3)]]
        row = {k:m1[k] for k in ('level','view','axis','metric','contrast','group','region','unit',
                'likelihood','chains','draws','tune','target_accept','positive_only')}
        if i==4:
            row.update(axis='interaction',group='Interaction',contrast='(DMD - WT in TA) - (DMD - WT in EOM)',
                       n_animals_A=3,n_animals_B=3,label_A='WT pairs',label_B='DMD pairs')
            for g,side in enumerate(('A','B')):
                f = frame.loc[(frame.cell//2)==g]
                row['n_obs_'+side] = len(f)
                row['n_images_'+side] = f.image.nunique()
        else:
            for k in m1:
                if k.endswith(('_A','_B')):
                    row[k] = m1[k]
        row.update(id=ident,variant=job['variant'],job_id=job['id'],short_region=job['region'],
                   fit_status='warn' if warn else 'ok', engine_fit_status=engine_status,
                   estimate_status='available',warning_message=','.join(warn),seed=job['seed'],
                   trace_path=str(trace.relative_to(ROOT)),prior_sd=info['prior_sd'],reference_sd=info['reference_sd'],
                   divergences=rec['divergences'],maxdepth=rec['maxdepth'],bfmi_min=float(min(bfmi)),
                   mean_accept=rec['accept'],ppc_fraction_over_one=over,ppc_fraction_total=total,
                   check_symbol='',check_delta=None,symbol_changed=False,**summary)
        row.update(statistics(arrays['median_contrast'][:,:,i]))
        for metric in ('mean','typical','link'):
            st = statistics(arrays[metric+'_contrast'][:,:,i])
            row['delta_'+metric] = st.pop('delta')
            row.update({metric+'_'+k:v for k,v in st.items()})
        rows.append(row)
    save(diag,dict(fingerprint=key, trace_sha256=sha(trace), job=job,source=rec,
                   bfmi=bfmi.tolist(), cells=CELLS, ppc=ppc, diagnostics=detailed,rows=rows))
    return rows


def shutil_free(path):
    import shutil
    return shutil.disk_usage(path).free
