"""Rebuild the 19 superviolin panels from original M1 observations and fits."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from threadpoolctl import threadpool_limits

from dmd_1x import stats_utils as util
from dmd_1x.paper_tables import (CIRCULARITY, COUNT, DMD, FERET, MUSCLES, PAIR,
                                 REGIONS, SOLIDITY, SPACING, TABLES, WT)
from .vector import INK, MUTED, W


DATA = Path('data/DMD_1X/results/statistics')
SHORT = dict(zip([WT,DMD,*MUSCLES,*REGIONS,'All compartments'],
                 ['WT','DMD','EOM','TA','SS','IMF','Pooled'], strict=True))
COLOR = {'*':'#006330', '†':'#9e4900', 'ns':'#9e242b'}
SCALES = {
    FERET: ('Minimum Feret diameter (µm)', (0,1.02), [.2,.4,.6,.8,1]),
    SOLIDITY: ('Solidity', (.68,1), [.7,.8,.9,1]),
    COUNT: ('Profiles per image', (0,88), [0,20,40,60,80]),
    SPACING: ('5NND (µm)', (.25,4.6), [1,2,3,4]),
    PAIR: ('Pair correlation integral (µm)', (-2.8,6.45), [-2,0,2,4,6]),
    CIRCULARITY: ('Circularity', (.12,.76), [.2,.4,.6]),
}
PALETTE = {k:[to_hex(np.array(c)*.85+.15) for c in util.blend_block_palette(v,3)]
           for k,v in util.GENOTYPE_MUSCLE_COLOR_STOPS.items()}


def load_inputs():
    obs = {}
    for key in ['no_compartment', 'ss', 'imf']:
        frame = pd.read_csv(DATA/'inputs'/f'measurements_cleaned_{key}_summary.csv',
                            dtype={'image':str})
        assert frame.image.is_unique and frame.Compartment.nunique() == 1
        obs[frame.Compartment.iloc[0]] = frame
    pooled = obs['All compartments']
    regional = pd.concat([obs[c] for c in REGIONS])
    assert len(pooled) == len(regional) == 498 and regional.image.is_unique
    assert set(pooled.image) == set(regional.image)
    assert pooled.Density.sum() == regional.Density.sum() == 11033
    summary = pd.read_csv(DATA/'tables/extended_summary.csv').set_index('id')
    assert summary.index.is_unique
    records = []
    for i, (axis, groups, regions, mapping) in enumerate(TABLES,1):
        table = pd.read_csv(DATA/'tables'/f'Table_{i}.csv')
        expected = [(p,m,g,c) for p,m in mapping if not p.startswith('AF')
                    for g in groups for c in regions]
        subset = table[~table.panel.str.startswith('AF')]
        assert list(subset[['panel','metric','group','region']].itertuples(index=False,name=None)) == expected
        for row in subset.itertuples():
            src = summary.loc[row.id]
            assert src.level == 'image_summary' and src.view == ('pooled' if axis=='pooled' else 'primary')
            assert src.axis == ('genotype' if axis=='genotype' else 'muscle')
            for col in ['metric','group','region','symbol','fit_status','positive_only','contrast',
                        'delta','HDI_low','HDI_high','pd_percent','n_obs_A','n_obs_B','unit']:
                assert src[col] == getattr(row,col), (row.id,col)
            symbol = '*' if row.HDI_low>0 or row.HDI_high<0 else '†' if row.pd_percent>=90 else 'ns'
            assert symbol == row.symbol and src.estimate_status == 'available'
            flags = ['divergences','rhat_max','ess_bulk_min','ess_tail_min','seed','check_symbol']
            records.append(dict(table=i, panel=row.panel, **{k:v for k,v in row._asdict().items()
                if k not in ['Index','panel',*flags]}, **{k:src[k] for k in flags}))
    fits = pd.DataFrame(records)
    assert len(fits) == fits.id.nunique() == 43 and fits.panel.nunique() == 19
    return obs, fits


def distribution(frame, fit, side):
    by_muscle = fit.contrast == 'TA - EOM'
    genotype = fit.group if by_muscle else (WT,DMD)[side]
    muscle = MUSCLES[side] if by_muscle else fit.group
    selected = frame[(frame.Condition==genotype) & (frame.Muscle==muscle)].dropna(subset=[fit.metric])
    if fit.positive_only:
        selected = selected[selected[fit.metric] > 0]
    assert len(selected) == (fit.n_obs_A,fit.n_obs_B)[side]
    assert set(selected.Block) == {1,2,3}
    values = selected[fit.metric].to_numpy()
    grid = util.build_density_grid(values)
    lo, hi = SCALES[fit.metric][1]
    assert lo <= values.min() and hi >= values.max(), (fit.panel,values.min(),values.max())
    grid = np.unique(np.clip(grid,lo,hi))
    series = [selected.loc[selected.Block==b,fit.metric].to_numpy() for b in [1,2,3]]
    matrix = np.stack([util.estimate_density(v,grid)*len(v) for v in series])
    key = (SHORT[genotype],SHORT[muscle])
    return dict(key=key, label=key[int(by_muscle)], n=len(selected), grid=grid,
                density=matrix, means=np.array([v.mean() for v in series]),
                rows=selected[['image','Block',fit.metric]].rename(columns={fit.metric:'value'}))


def bracket(p, mid, y, d, fit):
    mark = fit.symbol
    color = COLOR[mark]
    label = mark + (' ‡' if fit.fit_status=='warn' else '')
    size = 7.8 if mark != 'ns' else 6.7
    half = p.text(mid,y+(2.9 if mark=='*' else 2.1),label,size,True,color,'middle')/2+1.6
    assert half < d
    for s in (-1,1):
        p.path([(mid+s*d,y+2),(mid+s*d,y),(mid+s*half,y)],color,.57)


def violin(p, result, center, half_width, scale, fy):
    colors = PALETTE[result['key']]
    ys = fy(result['grid'])
    density = result['density']
    start = center - half_width*density.sum(axis=0)/scale
    edges = [start]+list(start + 2*half_width*np.cumsum(density,axis=0)/scale)
    for i, color in enumerate(colors):
        p.path([*zip(edges[i],ys),*zip(edges[i+1][::-1],ys[::-1])],
               None,fill=color,closed=True)
    for i, xx in enumerate(edges):
        p.path(zip(xx,ys),INK,.39 if i in (0,3) else .27)
    for i in [0,-1]:
        p.line(edges[0][i],ys[i],edges[-1][i],ys[i],INK,.35)
    means = result['means']
    ave = means.mean()
    sem = means.std(ddof=1)/np.sqrt(3)
    # Separate all three diamonds from the mean/SEM marker even if means coincide.
    dx = min(8.5, max(3.55, .25*half_width))
    for offset, mu, color in zip([-1.5,-.5,1.5],means,colors,strict=True):
        x, y = center+offset*dx, fy(mu)
        r = 1.53 if half_width < 15 else 1.88
        p.path([(x-r,y),(x,y-r),(x+r,y),(x,y+r)], '#0a1119', .44, color, True)
    x = center+.5*dx
    lo, hi = fy(ave-sem),fy(ave+sem)
    for color, lw in [('#ffffff',1.22),('#070b0d',.72)]:
        p.line(x,lo,x,hi,color,lw)
        for y in [lo,hi]:
            p.line(x-1.6,y,x+1.6,y,color,lw)
    p.dot(x,fy(ave),1.85,'#ffffff')
    p.dot(x,fy(ave),1.46,'#06080a')


class Charts:
    def __init__(self):
        self.obs, self.fits = load_inputs()
        self.source = []
        self.visited = []

    @threadpool_limits.wrap(limits=1)
    def draw(self,p,letter,x,y,w,h):
        panel = str(p.n)+letter
        fits = self.fits[self.fits.panel==panel]
        assert fits.metric.nunique() == 1
        metric = fits.metric.iloc[0]
        title, (lo,hi), ticks = SCALES[metric]
        if metric == SOLIDITY and p.n < 4:
            lo, ticks = .74,[.75,.8,.85,.9,.95,1]
        if metric == FERET and p.n < 4:
            lo = .12
        if metric == SPACING and p.n == 2:
            hi = 4.55
        left,right = x+22,x+w-2
        top, bottom = y+20,y+h-(13 if p.n==2 else 21)
        fy = lambda val: bottom-(val-lo)/(hi-lo)*(bottom-top)
        gap = (right-left)/len(fits)
        radius = min(gap*.186,39)
        offset = gap*.215
        with p.group(f'panel-{panel}'):
            p.text(x,y+7,letter,8.8,True)
            p.text(x+13,y+7,title,7.15,True,limit=w-13)
            for t in ticks:
                tick = f'{t:.2f}' if metric == SOLIDITY else (f'{t:.1f}' if metric in (FERET,CIRCULARITY) else str(t))
                ty = fy(t)
                p.line(left-1.7,ty,right,ty,'#d7dfe4' if t!=0 else '#b3c1ca',.33)
                p.text(left-3,ty+2,tick.replace('-','−'),6.2,False,MUTED,'end')
            p.path([(left,top),(left,bottom),(right,bottom)],'#40515d',.45)
            data = [(r, [distribution(self.obs[r.region],r,i) for i in [0,1]]) for r in fits.itertuples()]
            scale = max(d['density'].sum(axis=0).max() for r, pair in data for d in pair)
            for j,(r,pair) in enumerate(data):
                self.visited.append(r.id)
                mid = left+(j+.5)*gap
                with p.group(f'contrast-{panel}-{j+1}'):
                    bracket(p,mid,top-5.8,offset,r)
                    for i,d in enumerate(pair):
                        cx = mid+(-1 if i==0 else 1)*offset
                        with p.group(f'violin-{panel}-{j+1}-{i+1}'):
                            violin(p,d,cx,radius,scale,fy)
                        p.text(cx,bottom+8,d['label'],6.45,False,INK,'middle')
                        self.source.append(d['rows'].assign(panel=panel,id=r.id,
                            group='AB'[i],genotype=d['key'][0],muscle=d['key'][1],
                            region=SHORT[r.region],metric=metric))
                    if p.n != 2:
                        label = SHORT[r.region]
                        if r.contrast=='DMD - WT':
                            label = SHORT[r.group]+' '+label
                        elif p.n in (4,5):
                            label = 'DMD '+label
                        p.text(mid,bottom+16.3,label,6.45,True,INK,'middle')

    def save(self, dest):
        assert sorted(self.visited)==sorted(self.fits.id)
        self.fits.sort_values(['panel'],kind='stable').to_csv(dest/'M1_comparisons.csv',index=False)
        details = pd.concat(self.source,ignore_index=True)
        assert not details.duplicated(['id','image']).any()
        assert len(details) == self.fits[['n_obs_A','n_obs_B']].to_numpy().sum()
        details[['panel','id','group','genotype','muscle','region','metric','Block','image','value']].to_csv(
            dest/'M1_plotted_fields.csv',index=False)


def footer(p):
    with p.group('key'):
        p.line(6,498,W-6,498,'#abb9c2',.4)
        p.text(6,508,'Shades show individual rats. Diamonds show rat means. Black dots and bars show the mean of rat means ± SEM.',
               6.35,False,MUTED,limit=W-12)
        items = [('*  95% HDI excludes zero', COLOR['*']),
                 ('†  HDI includes zero, pd ≥ 90%',COLOR['†']),
                 ('ns  HDI includes zero, pd < 90%',COLOR['ns']),
                 ('‡  Sampler warning', INK)]
        for x,(s,c) in zip([6,116,245,388],items,strict=True):
            p.text(x,519,s,6.45,True,c)
