"""Approved paired DMD 1x analysis. Run in the project development container."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from dmd_1x.pipeline.stats_run import budget,log


def summarise(tasks,source,n):
    import pandas as pd
    from . import sampling as s, posterior
    jobs = s.parallel(tasks,posterior.summarize,(source,),min(n,12),'summarize')
    rows = pd.DataFrame([row for job in jobs for row in job])
    return rows.sort_values(['variant','job_id','id']).reset_index(drop=True)


def draw(rows,root,preview):
    from . import figures
    return figures.render(root,rows,preview=preview)


def flagged(rows):
    return set(map(tuple,rows.loc[rows.engine_fit_status!='ok',['variant','job_id']].values))


def checks(tasks,source,n,rows):
    """Replicate sampler flags and manuscript stars sensitive to one chain."""
    import numpy as np
    from . import sampling as s, reports, stability
    sampler_flags = flagged(rows)
    panels = dict(reports._panels())
    sensitive = set()
    for row in rows.loc[rows.level=='image_summary'].itertuples():
        if (row.axis,row.group,row.region,row.metric) not in panels:
            continue
        with np.load(s.ROOT/row.trace_path) as trace:
            result = stability.assess(trace['median_contrast'][:,:,reports.DRAW_INDEX[row.group]])
        if result['star_sensitive']:
            sensitive.add((row.variant,row.job_id))
    selected = sampler_flags | sensitive
    reruns = [dict(j,seed=j['seed']+100000, repeat=True) for j in tasks
              if (j['variant'],j['id']) in selected]
    if not reruns:
        return rows
    log('Replication',len(sampler_flags),'sampler flags and',len(sensitive),'chain-sensitive manuscript fits')
    s.run(reruns,source,n)
    other = summarise(reruns,source,n)
    def reason(key):
        return ','.join(label for label,group in [('sampler',sampler_flags),('chain_sensitivity',sensitive)]
                        if key in group)
    other['check_reason']=[reason((r.variant,r.job_id)) for r in other.itertuples()]
    other.to_csv(s.ROOT/'replication.csv',index=False)
    keyed=other.set_index(['variant','id'])
    for idx,r in rows.iterrows():
        if (r.variant,r.job_id) not in selected:
            continue
        row=keyed.loc[(r.variant,r.id)]
        rows.at[idx,'check_reason']=row.check_reason
        rows.at[idx,'check_symbol']=row.symbol
        rows.at[idx,'check_delta']=row.delta
        rows.at[idx,'check_message']=row.warning_message
        rows.at[idx,'check_trace']=row.trace_path
        rows.at[idx,'symbol_changed']=bool(r.symbol!=row.symbol)
    return rows


def verify_draws(rows,root):
    import numpy as np
    from .posterior import statistics,contrasts
    from .sampling import grid
    ids={j['id']:j['ids']+[j['id']+'__interaction'] for j in grid()}
    for path,batch in rows.groupby('trace_path'):
        ordered = batch.set_index('id').loc[ids[batch.job_id.iloc[0]]]
        with np.load(root/path) as trace:
            for name in ('median','mean','typical','link'):
                vals = trace[name+'_contrast']
                if not np.allclose(vals,contrasts(trace[name+'_cell'])):
                    raise ValueError(f'Bad draw alignment for {path}')
                for i,(_,r) in enumerate(ordered.iterrows()):
                    st = statistics(vals[:,:,i])
                    for k,v in st.items():
                        key = k if name=='median' else 'delta_'+name if k=='delta' else name+'_'+k
                        if r[key]!=v:
                            raise ValueError(f'{path} {key} mismatch')


def outputs(rows,source,n,preview=False,only_index=False):
    from . import sampling as s, reports, stability
    from .sampling import save,sha
    root=s.ROOT/'preview' if preview else s.ROOT
    root.mkdir(exist_ok=True)
    rows.to_csv(root/'estimates.csv',index=False)
    if preview:
        for name in ('inputs.json','run.json'):
            shutil.copyfile(s.ROOT/name,root/name)
    methods=Path(__file__).with_name('METHODS.md')
    if methods.is_file():
        shutil.copyfile(methods,root/methods.name)
    if len(rows)!=(90 if preview else 1530):
        raise ValueError('Missing estimates')
    verify_draws(rows,s.ROOT)
    stability_summary=stability.export(root,rows)
    manifest=root/'figures.json'
    if only_index:
        files=json.loads(manifest.read_text())
    else:
        partitions = [g for _,g in rows.groupby(['level','metric','view','variant'])]
        pieces=s.parallel(partitions,draw,(root,preview),min(n,20),'superplots')
        files={k:v for piece in pieces for k,v in piece.items()}
        save(manifest,files)
    if len(files)!=(234 if preview else 3468):
        raise ValueError(f'Incomplete plots {len(files)}')
    log('Validate and link',len(files),'figures')
    audit=reports.build(root,rows,files,preview=preview)
    fits=rows.drop_duplicates(['job_id','variant'])
    audit.update(fits=len(fits),contrasts=len(rows),engine_warnings=len(flagged(rows)),
        chain_sensitivity=stability_summary,
        independent_repeats=int(fits.check_symbol.fillna('').ne('').sum()),
        warnings=int((fits.fit_status!='ok').sum()),divergences=int(fits.divergences.sum()),
        changed_in_replication=int(rows.symbol_changed.sum()),figures_sha256=sha(manifest),
        estimates_sha256=sha(root/'estimates.csv'),file_integrity=True,
        run_source=source,outputs_verified_at=time.time())
    save(root/'validation.json',audit)
    log('Verified',root,len(rows),'estimates',len(files),'plots',len(flagged(rows)),'sampler flags')
    return audit


def main():
    n=budget()
    os.environ['RAYON_NUM_THREADS']='4'
    from . import sampling as s, inputs
    from .sampling import ROOT,save
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Stop after validating 18 representative fits')
    parser.add_argument('--reports-only',action='store_true',help='Verify and reuse complete posterior traces')
    parser.add_argument('--index-only',action='store_true',help='Reuse complete plots and rebuild the final index')
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'run.lock').open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.time()
        log('Checking the saved cohort and all M1 traces')
        info=inputs.verify()
        if (ROOT/'inputs.json').exists() and json.loads((ROOT/'inputs.json').read_text())!=info:
            raise ValueError('Verified baseline changed')
        if not (ROOT/'inputs.json').exists():
            save(ROOT/'inputs.json',info)
        source=s.preflight()
        tasks=s.grid()
        pilot=[j for j in tasks if j['pilot']]
        reporting=args.reports_only or args.index_only
        run_info=dict(start=start,source=source,tasks=tasks,cpus=sorted(os.sched_getaffinity(0)))
        previous = ROOT/'run.json'
        if previous.exists():
            saved = json.loads(previous.read_text())
            if saved['source']==source and saved['tasks']==tasks:
                run_info = saved
        if not reporting:
            save(previous,run_info)
        if not reporting:
            s.run(pilot,source,n)
            rows=summarise(pilot,source,n)
            audit=outputs(rows,source,n,preview=True)
            if (audit['divergences'] or rows.median_rhat_max.max()>1.01 or
                rows.median_ess_bulk_min.min()<400 or rows.median_ess_tail_min.min()<400):
                raise ValueError('Review pilot sampler diagnostics')
            if args.preview:
                return
            log('Pilot validated. Continuing with all variants.')
            s.run(tasks,source,n)
        elif not all(s.checkpoint(j,source) for j in tasks):
            raise RuntimeError('Incomplete run')
        rows=summarise(tasks,source,n)
        rows=checks(tasks,source,n,rows)
        outputs(rows,source,n,only_index=args.index_only)
        if s.fingerprint()!=source:
            raise RuntimeError('Input or model changed')
        run_info.setdefault('finish',time.time())
        run_info['report_updated']=time.time()
        save(ROOT/'run.json',run_info)
        log('Complete',ROOT/'index.html')


if __name__=='__main__':
    main()
