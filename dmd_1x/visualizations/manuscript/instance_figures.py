"""Rebuild all nine DMD plates with revised M1 comparisons and frozen observations.

Run from the project root in the Dev Container. The earlier image-mean draft and
the statistical output directories are read only. No sampling takes place here.
"""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pypdfium2 as pdf
from threadpoolctl import threadpool_limits

from dmd_1x import stats_utils as util
from dmd_1x.paper_tables import TABLES, COUNT, PAIR, CV, WT, DMD, MUSCLES
from dmd_1x.pipeline.stats_data import PROFILE, IMAGE
from . import build
from .graphs import SHORT, COLOR, PALETTE, violin
from .vector import INK, MUTED, W, Page

ROOT = Path("outputs/manuscript_M1_instance")
DEST = ROOT / "Manuscript"
SOURCE = DEST / "Sources"
DATA = Path("data/DMD_1X/results/statistics_scaled")
WORD = "Manuscript_TEM_EOM_M1_draft.docx"
COMBINED = "Figures_M1_instance.pdf"
MAIN = "Main_figures_M1_instance.pdf"
SUPP = "Supplementary_figures_M1_instance.pdf"
PAGES = (1, 2, 3, 4, 5, "AF1", "AF2", "AF3", "AF4")
TITLES = [*build.TITLES, "WT morphology and Voronoi measures, pooled",
          "WT morphology and spatial organisation by compartment",
          "Profile area and elongation by genotype and muscle",
          "Spatial organisation by genotype and muscle"]
PROFILE_METRIC = {IMAGE[key]: metric for key, metric in PROFILE.items()}
LOG = {"Corrected_area", "Elongation", "Voronoi_Cell_Area"}
# Bounds include every eligible observation. The pair correlation integral
# has a separate WT-only scale because the largest DMD field exceeds 20 µm.
AXES = {
    "Minimum_Feret_Diameter": ("Minimum Feret diameter (µm)", 0, 2.2, [0,.5,1,1.5,2]),
    "Solidity": ("Solidity (S)", .08, 1, [.1,.5,.8,.95,1]),
    "Circularity": ("Circularity", 0, .84, [0,.2,.4,.6,.8]),
    "5NND": ("5NND (µm)", 0, 4.5, [0,1,2,3,4]),
    "Corrected_area": ("Corrected area (µm²)", .0001, 4, [.0001,.001,.01,.1,1,4]),
    "Elongation": ("Elongation", 1, 30, [1,2,4,8,16,30]),
    "Voronoi_Cell_Area": ("Voronoi cell area (µm²)", .01, 100, [.01,.1,1,10,100]),
    COUNT: ("Profiles per image", 0, 84, [0,20,40,60,80]),
    CV: ("Voronoi area CV", 0, 1.86, [0,.4,.8,1.2,1.6]),
    PAIR: ("Pair correlation integral (µm)", -2.6, 21.5, [-2,0,5,10,15,20]),
}


def filename(n):
    head = f"Figure_{n}" if isinstance(n,int) else f"Additional_file_{n[-1]}"
    return head + "_M1_instance"


def read(path, **kw):
    return pd.read_csv(path, float_precision="round_trip", **kw)


def fits():
    """Keep the original panel allocation and order. Match on all strata."""
    data = read(DATA/"tables/extended_summary.csv")
    keys = ["level","view","axis","group","region","metric"]
    lookup = data.set_index(keys, drop=False).sort_index()
    diagnostics = read(DATA.parent/"comparison_scaled/direct.csv").set_index("id")
    assert lookup.index.is_unique and diagnostics.index.is_unique
    records = []
    for i, (axis, groups, regions, mapping) in enumerate(TABLES,1):
        table = read(DATA/f"tables/Table_{i}.csv")
        expected = [(p,m,g,c) for p,m in mapping for g in groups for c in regions]
        assert list(table[["panel","metric","group","region"]].itertuples(index=False,name=None)) == expected
        for r in table.itertuples():
            idx = ("pooled" if axis=="pooled" else "primary",
                   "genotype" if axis=="genotype" else "muscle",r.group,r.region)
            image = lookup.loc[("image_summary",*idx,r.metric)]
            assert image.id==r.id and image.symbol==r.symbol
            if r.metric in PROFILE_METRIC:
                src = lookup.loc[("instance",*idx,PROFILE_METRIC[r.metric])]
            else:
                assert r.metric in (COUNT,PAIR,CV)
                src = image
            assert src.contrast == r.contrast and src.unit == r.unit and src.estimate_status=="available"
            symbol = "*" if src.HDI_low>0 or src.HDI_high<0 else "†" if src.pd_percent>=90 else "ns"
            diag = diagnostics.loc[src.id]
            assert symbol == src.symbol == diag.M1_symbol
            assert src.delta == diag.M1_delta and src.HDI_low==diag.M1_HDI_low and src.HDI_high==diag.M1_HDI_high
            records.append(dict(table=i,panel=r.panel,image_id=r.id,image_metric=r.metric,
                                image_symbol=r.symbol,**src.to_dict(),review=diag.M1_review,
                                star_sensitive=diag.M1_star_sensitive,repeat_change=diag.M1_repeat_change))
    result = pd.DataFrame(records)
    assert result.id.nunique()==len(result)==84 and result.panel.nunique()==38
    assert result.level.value_counts().to_dict()=={"instance":57,"image_summary":27}
    return result


def observations():
    inputs = DATA/"inputs"
    parts = {}
    for suffix in ["", "_no_compartment", "_no_compartment_summary", "_ss_summary", "_imf_summary"]:
        df = read(inputs/f"measurements_cleaned{suffix}.csv",dtype={"image":str})
        level = "image_summary" if suffix.endswith("summary") else "instance"
        if level=="instance":
            assert len(df)==11033 and not df.duplicated(["image","Id"]).any()
            df["Id"] = df.Id.astype("Int64")
        else:
            assert df.image.is_unique
            df["Id"] = pd.Series(pd.NA,index=df.index,dtype="Int64")
        for region,frame in df.groupby("Compartment"):
            assert (level,region) not in parts
            parts[level,region]=frame
    assert len(parts)==6
    return parts


def display(metric, values):
    if metric=="Solidity":
        return 1-np.sqrt(1-np.asarray(values))
    return np.log10(values) if metric in LOG else np.asarray(values)


def original(metric, grid):
    if metric=="Solidity":
        return 1-(1-grid)**2
    return 10**grid if metric in LOG else grid


def samples(frame, fit, side):
    muscle_axis = fit.axis=="muscle"
    gt = fit.group if muscle_axis else (WT,DMD)[side]
    mu = MUSCLES[side] if muscle_axis else fit.group
    metric = fit.metric
    group = frame.loc[(frame.Condition==gt)&(frame.Muscle==mu)].dropna(subset=[metric])
    if fit.positive_only:
        group = group.loc[group[metric]>0]
    assert len(group)==(fit.n_obs_A,fit.n_obs_B)[side]
    assert group.image.nunique()==(fit.n_images_A,fit.n_images_B)[side]
    assert (fit.label_A,fit.label_B)[side]==(mu if muscle_axis else gt)
    assert set(group.Block)=={1,2,3}
    values = group[metric].to_numpy()
    _,lo,hi,_ = AXES[metric]
    assert lo <= values.min() <= values.max() <= hi,(fit.id,values.min(),values.max())
    raw = [values[group.Block.to_numpy()==b] for b in (1,2,3)]
    # Estimate densities on the display scale over each group's observed range.
    # Rat means and their standard errors are calculated in physical units.
    grid = np.linspace(*display(metric,[values.min(),values.max()]),256)
    matrix = np.stack([util.estimate_density(display(metric,v),grid)*len(v) for v in raw])
    assert np.isfinite(matrix).all() and matrix.sum(axis=0).max()>0
    key = SHORT[gt],SHORT[mu]
    return dict(key=key,label=key[int(muscle_axis)],grid=original(metric,grid),
                density=matrix,means=np.array([v.mean() for v in raw]),
                rows=group[["image","Id","Block",metric]].rename(columns={metric:"value"}))


def mark(fit):
    return fit.symbol+(" ‡" if fit.review else "")


def bracket(p, mid, y, d, fit, *, diagnostics=True):
    color = COLOR[fit.symbol]
    size = 7.7 if fit.symbol!="ns" else 6.6
    label = mark(fit) if diagnostics else fit.symbol
    half = p.text(mid,y+(2.9 if fit.symbol=="*" else 2.1),label,size,True,color,"middle")/2+1.4
    assert half<d,(fit.id,half,d)
    for sign in (-1,1):
        p.path([(mid+sign*d,y+2),(mid+sign*d,y),(mid+sign*half,y)],color,.57)


class Charts:
    show_diagnostics = True

    def __init__(self):
        self.obs, self.fits = observations(), fits()
        self.source = []
        self.visited = []

    @threadpool_limits.wrap(limits=1)
    def draw(self,p,letter,x,y,w,h):
        panel = f"{p.n}{letter}"
        rows = self.fits.loc[self.fits.panel==panel]
        assert rows.metric.nunique()==rows.level.nunique()==1
        metric = rows.metric.iloc[0]
        title,lo,hi,ticks = AXES[metric]
        if metric==PAIR and p.n in (2,3):
            lo,hi,ticks = -2.6,6.45,[-2,0,2,4,6]
        # A compartment-specific figure can occupy any position in a draft.
        assert rows["view"].nunique()==1
        pooled = rows["view"].iloc[0]=="pooled"
        left,right = x+(27 if metric=="Corrected_area" else 21),x+w-2
        top,bottom = y+20,y+h-(13 if pooled else 21)
        lower,upper = display(metric,[lo,hi])
        def fy(value):
            return bottom-(display(metric,value)-lower)/(upper-lower)*(bottom-top)
        gap = (right-left)/len(rows)
        radius,offset = min(gap*.186,39), gap*.215
        level = "Profiles" if rows.level.iloc[0]=="instance" else "Images"
        if metric in LOG:
            level += " · log"
        elif metric=="Solidity":
            level += " · 1 − √(1 − S) scale"
        with p.group(f"panel-{panel}"):
            p.text(x,y+7,letter,8.8,True)
            width = p.text(x+w-2,y+7,level,6.1,False,MUTED,"end")
            p.text(x+12,y+7,title,7.05,True,limit=w-18-width)
            for tick in ticks:
                ty=fy(tick)
                txt = f"{tick:g}".replace("-","−")
                p.line(left-1.6,ty,right,ty,"#d7dfe4" if tick!=0 else "#b3c1ca",.33)
                p.text(left-3,ty+2,txt,6.15,False,MUTED,"end")
            p.path([(left,top),(left,bottom),(right,bottom)],"#40515d",.45)
            for j,r in enumerate(rows.itertuples()):
                self.visited.append(r.id)
                mid=left+(j+.5)*gap
                with p.group(f"contrast-{panel}-{j+1}"):
                    bracket(p,mid,top-5.8,offset,r,diagnostics=self.show_diagnostics)
                    for side in (0,1):
                        d = samples(self.obs[r.level,r.region],r,side)
                        cx = mid+(-1 if side==0 else 1)*offset
                        with p.group(f"violin-{panel}-{j+1}-{side+1}"):
                            violin(p,d,cx,radius,d["density"].sum(axis=0).max(),fy)
                        p.text(cx,bottom+8,d["label"],6.45,False,INK,"middle")
                        self.source.append(d["rows"].assign(panel=panel,id=r.id,
                            group="AB"[side],genotype=d["key"][0],muscle=d["key"][1],
                            region=SHORT[r.region],metric=metric,level=r.level))
                    if not pooled:
                        label = SHORT[r.region]
                        if r.axis=="genotype" or r.group==DMD:
                            label=SHORT[r.group]+" "+label
                        p.text(mid,bottom+16.3,label,6.45,True,INK,"middle")

    def save(self):
        assert sorted(self.visited)==sorted(self.fits.id)
        details = pd.concat(self.source,ignore_index=True)
        assert not details.duplicated(["id","image","Id"]).any()
        assert len(details)==self.fits[["n_obs_A","n_obs_B"]].to_numpy().sum()
        self.fits.to_csv(SOURCE/"M1_comparisons.csv",index=False)
        details[["panel","id","group","genotype","muscle","region","level","metric","Block",
                 "image","Id","value"]].to_csv(SOURCE/"M1_plotted_observations.csv",index=False)
        print("Plotted",len(details),"records in",len(self.visited),"comparisons.")


def footer(p, *, diagnostics=True):
    with p.group("key"):
        p.line(6,498,W-6,498,"#abb9c2",.4)
        p.text(6,508,"Shades identify rats. Diamonds show rat means. Black dots and bars show the mean of the three rat means ± SEM.",
               6.32,False,MUTED,limit=W-12)
        items = [("*  95% HDI excludes zero", COLOR["*"]),
                 ("†  HDI includes zero, pd ≥ 90%",COLOR["†"]),
                 ("ns  HDI includes zero, pd < 90%",COLOR["ns"])]
        if diagnostics:
            items.append(("‡  Check diagnostics", INK))
            positions = [(x,"start") for x in (6,116,245,388)]
        else:
            positions = [(6,"start"), (W/2-9,"middle"), (W-6,"end")]
        for (x,align),(s,c) in zip(positions,items,strict=True):
            p.text(x,519,s,6.42,True,c,align)


def supplement(p,charts):
    n = int(p.n[-1])
    p.text(6,11,f"Additional file {n}",8.2,True)
    if n<=2:
        p.text(W-6,11,"WT, pooled SS and IMF" if n==1 else "WT by compartment",7,True,MUTED,"end")
    else:
        for j,(gen,muscle) in enumerate([("WT","EOM"),("DMD","EOM"),("WT","TA"),("DMD","TA")]):
            x=182+77*j
            for k,color in enumerate(PALETTE[gen,muscle]):
                p.line(x+k*4,8.6,x+(k+1)*4,8.6,color,5.9)
            p.text(x+15.2,11,f"{muscle} {gen}",6.35,True)
    p.line(6,17,W-6,17,"#b7c3ca",.4)
    if n<=2:
        for j,c in enumerate("ABCDE" if n==1 else "ABCDEF"):
            x = 126.5 if n==1 and j==4 else 6+(j%2)*241
            charts.draw(p,c,x,25+157*(j//2),229,149)
    else:
        for j,c in enumerate("ABCD"):
            charts.draw(p,c,312 if j%2 else 6,25+236*(j//2),164 if j%2 else 296,226)
    footer(p)


def main():
    for name in ["Figures","Editable","Sources"]:
        (DEST/name).mkdir(exist_ok=True,parents=True)
    previous=build.DEST/WORD
    if not (DEST/WORD).exists():
        shutil.copyfile(previous,DEST/WORD)
    assert build.digest(previous)==build.digest(DEST/WORD)
    plates, charts = build.Plates(),Charts()
    for n,title in zip(PAGES,TITLES,strict=True):
        p=Page(n,DEST,title,basename=filename(n))
        if n==1:
            build.workflow(p,plates,profiles=True)
        elif isinstance(n,int):
            {2:build.pooled,3:build.regional,4:build.disease,5:build.disease}[n](p,plates,charts,key=footer)
        else:
            supplement(p,charts)
        p.save()
    records=pd.DataFrame(plates.records)
    assert records.to_csv(index=False)==(build.DEST/"Sources/Micrographs.csv").read_text()
    records.to_csv(SOURCE/"Micrographs.csv",index=False)
    charts.save()
    for name,ids in [(MAIN,PAGES[:5]),(SUPP,PAGES[5:]),(COMBINED,PAGES)]:
        with pdf.PdfDocument.new() as merged:
            for n in ids:
                with pdf.PdfDocument(DEST/"Figures"/(filename(n)+".pdf")) as part:
                    merged.import_pages(part)
            merged.save(DEST/name)


if __name__=="__main__":
    main()
