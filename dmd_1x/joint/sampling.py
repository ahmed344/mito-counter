"""Reproducible, per-fit joint checkpoints and resource-bounded execution."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.special import expit, betaincinv

from dmd_1x.pipeline import stats_fit
from dmd_1x.pipeline.dataset import RESULTS, sha
from dmd_1x.pipeline.stats_run import log
from . import inputs, model

ROOT = RESULTS / 'joint_statistics_scaled'
PILOT = {('SS','Profile_density'),('IMF','Area_fraction'),('pooled','Corrected_area'),
         ('IMF','Solidity_mean'),('SS','Circularity'),('pooled','Pair_Correlation_integral')}


def save(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def archive(path, **arrays):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def fingerprint():
    return dict(m1=stats_fit.fingerprint(),inputs=sha(ROOT/'inputs.json'),
                source={f:sha(Path(__file__).with_name(f+'.py'))
                        for f in ('inputs','model','density','sampling')},
                libraries={p:version(p) for p in ['nutpie','numba','llvmlite','pyarrow']})


def grid():
    tasks = []
    for job in inputs.jobs():
        for i,v in enumerate(model.VARIANTS):
            tasks.append(dict(job, variant=v, seed=job['seed']+1000*i,
                              pilot=(job['region'],job['metric']) in PILOT))
    if len(set(j['seed'] for j in tasks)) != 306 or sum(j['pilot'] for j in tasks)!=18:
        raise ValueError('Invalid fit grid')
    return sorted(tasks, key=lambda j: (not j['pilot'], j['likelihood']!='skew_student_t',
                                        j['level']!='instance', j['likelihood']!='beta'))


def path_for(job,source):
    stage = 'checks' if job.get('repeat') else 'fits'
    return ROOT/stage/job['variant']/job['id']/stats_fit.signature(job, source)[:16]


def checkpoint(job,source):
    folder = path_for(job,source)
    meta, trace = folder/'sample.json', folder/'nuts.npz'
    if meta.exists() and trace.exists():
        record = json.loads(meta.read_text())
        if (record['signature']==stats_fit.signature(job,source) and record['job']==job
                and record['digest']==sha(trace)):
            return record


def effects(a, d):
    """From grand and genotype coefficients for average and difference to cells."""
    return np.stack([a[:,0]+g*d[:,0]+m*(a[:,1]+g*d[:,1])
                     for g in (-.5,.5) for m in (-.5,.5)],axis=1)


def prior_check(job, data, info):
    """Simulate implied conditional cell medians for a typical rat and field."""
    rng = np.random.default_rng(job['seed']+400000)
    n = 4096
    centres, sa, sd = data[3:5,:3].T
    a = rng.normal(centres,sa,(n,2))
    d = rng.normal(0.,sd,(n,2))
    loc = effects(a,d)
    offsets = info['offset']
    if job['likelihood']=='beta':
        mean = expit(loc)
        k = np.exp(rng.normal(data[1,:4],1.6,(n,4)))
        med = betaincinv(mean*k, (1-mean)*k, .5)
    elif job['likelihood']=='lognormal':
        var = np.exp(2*rng.normal(data[1,:4],1.,(n,4)))
        if data[0,2]:
            var += np.exp(2*rng.normal(data[2,:4],.9,(n,4)))
        med = offsets+np.exp(loc-.5*var)
    else:
        nu = rng.exponential(10,(n,4))+2
        a = 1+nu*expit(rng.normal(0,3,(n,4)))
        b = nu+2-a
        u = betaincinv(a,b,.5)
        med = loc + np.exp(rng.normal(data[1,:4],1.,(n,4)))*(u-.5)*np.sqrt((nu+2)/(u*(1-u)))
    inter = med[:,3]-med[:,1]-med[:,2]+med[:,0]
    if not np.isfinite(med).all():
        raise ValueError('Non-finite prior predictions')
    return dict(typical_cell_median_quantiles=np.quantile(med,[.025,.5,.975],axis=0).tolist(),
                interaction_quantiles=np.quantile(inter,[.025,.5,.975]).tolist(),
                fraction_medians_above_one=float(np.mean(med>1)) if job['metric']=='Area_fraction' else None)


def fit(job,source):
    start=time.monotonic()
    if shutil.disk_usage(ROOT).free < 6*1024**3:
        raise RuntimeError('Less than 6 GiB free')
    folder = path_for(job,source)
    folder.mkdir(parents=True,exist_ok=True)
    data,x,info,frame = model.design(job,job['variant'])
    prior = prior_check(job,data,info)
    q,s = model.sample(job,data,x)
    if (q.shape!=(4,job['draws'],len(x)) or not np.isfinite(q).all()
        or s.tuning.values.any() or not np.isfinite(s.logp.values).all()):
        raise RuntimeError('Invalid posterior trace')
    trace = folder/'nuts.npz'
    archive(trace,theta=q,**{k:s[k].values for k in s.data_vars})
    record = dict(signature=stats_fit.signature(job,source), job=job, digest=sha(trace),
                  seconds=round(time.monotonic()-start,3), design=info, prior=prior,
                  divergences=int(s.diverging.sum()), maxdepth=int(s.maxdepth_reached.sum()),
                  accept=float(s.mean_tree_accept.mean()), mean_steps=float(s.n_steps.mean()))
    save(folder/'sample.json',record)
    return record


def parallel(items, func, args, workers, stage):
    if not items:
        return []
    log(stage, len(items), 'tasks with', workers, 'workers')
    results = []
    errors = []
    with ProcessPoolExecutor(min(workers,len(items)),mp_context=mp.get_context('spawn')) as pool:
        running = {pool.submit(func,item,*args):item for item in items}
        for n,f in enumerate(as_completed(running),1):
            item = running[f]
            label = (item['variant']+' '+item['id'] if isinstance(item,dict) and 'variant' in item
                     else str(n))
            try:
                result = f.result()
                results.append(result)
                if func==fit:
                    log(n,stage,label,result['seconds'],'s',result['divergences'],'divergences',
                        result['maxdepth'],'depth hits')
                elif n%10==0 or n==len(items):
                    log(stage,n,'/',len(items))
            except Exception:
                import traceback
                traceback.print_exc()
                errors.append(label)
    if errors:
        raise RuntimeError(f'{stage} failed: {errors}')
    return results


def run(tasks,source,n):
    if fingerprint()!=source:
        raise RuntimeError('Source or input change')
    pending = [j for j in tasks if not checkpoint(j,source)]
    parallel(pending,fit,(source,),min(n//4,7),'sample')
    if fingerprint()!=source or not all(checkpoint(j,source) for j in tasks):
        raise RuntimeError('Source mismatch or missing verified traces')


def preflight():
    check = json.loads((ROOT/'inputs.json').read_text())
    source = fingerprint()
    if check['source']!=source['m1'] or not check['ok'] or check['fits']!=408:
        raise ValueError('M1 input verification required')
    return source


if __name__ == '__main__':
    from dmd_1x.pipeline.stats_run import budget
    n = budget()
    run([j for j in grid() if j['pilot']],preflight(),n)
