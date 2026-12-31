"""Build the five main figures from saved image-level M1 fits, without refitting."""
import hashlib
from pathlib import Path
import shutil

import pandas as pd
from PIL import Image
import pypdfium2 as pdf

from .graphs import Charts, PALETTE, footer
from .vector import INK, W, MUTED, Page


ROOT = Path('outputs/manuscript_M1')
ASSETS = ROOT/'assets/fields'
DEST = ROOT/'Manuscript'
OLD = Path('dmd_1x/article')
OLD_DOC = next(OLD.glob('*_corrected.docx'))
OLD_FIG = OLD/'corrected_figures/Figure_1_corrected.pdf'
TITLES = [
    'TEM and mitochondrial segmentation workflows',
    'WT extraocular and tibialis anterior muscle, pooled across compartments',
    'WT extraocular and tibialis anterior muscle by compartment',
    'Mitochondrial morphology by genotype and muscle',
    'Mitochondrial profile counts and spacing by genotype and muscle',
]
TEAL = '#006d65'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Plates:
    def __init__(self, *extra_sources):
        self.catalog = pd.concat([
            pd.read_csv(src/'fields.csv',dtype={'field_id':str}).assign(folder=src)
            for src in (ASSETS, *extra_sources)
        ], ignore_index=True).set_index('stem')
        assert self.catalog.index.is_unique
        self.records = []

    def tem(self, p, panel, stem, x, y, w, bar_nm, view='overlay', crop=None, dpi=510):
        field = self.catalog.loc[stem]
        path = field.folder/f'{stem}_{view}.png'
        with Image.open(path) as src:
            assert src.size==(4096,4096)
            a,b,nx,ny = tuple(map(int,crop)) if crop is not None else (0,0,*src.size)
            assert 0<=a<=4096-nx and 0<=b<=4096-ny
            sub = src.crop((a,b,a+nx,b+ny))
        h = w*ny/nx
        # Resize the entire crop uniformly, without image enhancement or rescaling intensity.
        width = min(nx,round(w*dpi/72))
        if width < nx:
            sub = sub.resize((width,round(width*ny/nx)),Image.Resampling.LANCZOS)
        length = w*bar_nm/field.nm_per_px/nx
        alt = f'{panel}  {stem}  {view}  field {field.field_id}  {bar_nm} nm'
        with p.group(f'TEM-{panel}-{view}'):
            p.image(sub,x,y,w,h,alt)
            # A fine, dark surround keeps the white bar legible over a bright margin.
            x1,y1=x+w-min(4,w*.03),y+h-min(4,w*.037)
            p.line(x1-length-.34,y1,x1+.34,y1,'#11161b',1.9)
            p.line(x1-length,y1,x1,y1,'#ffffff',1.23)
        self.records.append(dict(panel=panel,view=view,field_id=field.field_id,
            genotype=field.genotype,muscle=field.muscle,compartment=field.compartment,sample=field['sample'],
            nm_per_pixel=field.nm_per_px,bar_nm=bar_nm,bar_pt=length,x_pt=x,y_pt=y,w_pt=w,h_pt=h,
            x_px=a,y_px=b,width_px=nx,height_px=ny,embedded_width=sub.width,embedded_height=sub.height,
            segmented_in_full_field=field.raw_count,eligible_in_full_field=field['count'],
            file=path.name,image_sha256=digest(path),dm3=field.dm3,dm3_sha256=field.dm3_sha256,
            native=field.native,native_sha256=field.native_sha256,labels=field['labels'],
            labels_sha256=field.labels_sha256))

    def save(self):
        df=pd.DataFrame(self.records)
        assert not df.duplicated(['field_id','view']).any()
        assert len(df)==26 and df.field_id.nunique()==22
        df.to_csv(DEST/'Sources/Micrographs.csv',index=False)


def workflow(p, plates, *, profiles=False, examples=None):
    # The archived PDF contains one native 1953 × 2632 raster and the vector K.
    # Directly extract only the left-hand workflow and its lower summary.
    with pdf.PdfDocument(OLD_FIG) as original:
        page=original[0]
        obj, = [o for o in page.get_objects() if o.type==3]
        bmp = obj.get_bitmap()
        im = bmp.to_pil()
        assert im.size == (1953,2632)
        left = im.crop((10,930,988,2495))
    with p.group('initial-workflow-C-D-E-F-K'):
        p.image(left,42.15,196.98,978*72/350,1565*72/350,'Initial workflow development and left branch of K')
        p.text(41.55,398.1,'K',8.05,True)
    if examples is None:
        for letter,muscle,x,sy in [('A','EOM',54.2,280),('B','TA',250.55,595)]:
            p.text(x,16.3,letter+'  '+muscle,8.85,True)
            plates.tem(p,'1'+letter,f'WT_{muscle}_SS_1',x,22.4,184.15,1000,'gray',(0,sy,4096,3500),520)
        specimen='WT muscle'
        panels=[('SS','WT_EOM_SS_2',None),('IMF','WT_EOM_IMF_2',None)]
    else:
        panels=[(comp,*examples[comp]) for comp in ('IMF','SS')]
        labels=['Intermyofibrillar (IMF)','Subsarcolemmal (SS)']
        for j,(comp,stem,crop) in enumerate(panels):
            x=(54.2,250.55)[j]
            assert plates.catalog.loc[stem,'compartment']==comp
            p.text(x,16.3,'AB'[j]+'  '+labels[j],8.85,True,limit=184.15)
            plates.tem(p,'1'+'AB'[j],stem,x,22.4,184.15,1000,'gray',crop,520)
        specimen='WT EOM'
    p.text(54.2,190.6,specimen+' at 4800×. Scale bars in A–B and G–J, 1 µm.',6.55,False,MUTED)
    with p.group('quantitative-workflow'):
        x=250.55
        p.path([(x,201.65),(434.7,201.65),(434.7,386.35),(x,386.35)],'#82b2ad',.6,closed=True)
        p.text(256.5,216.0,'Final quantitative workflow',7.95,True,TEAL,limit=174)
        p.text(256.5,226.9,'498 fields at 4800× across both muscles',6.2,False,MUTED)
        note=('WT EOM examples from separate acquisitions' if examples is None
              else 'Same fields and crops as in A and B')
        p.text(256.5,234.5,note,6.2,False,MUTED,limit=175)
        for j,(comp,stem,crop) in enumerate(panels):
            a,b='GH'[j],'IJ'[j]
            if examples is None:
                x0,width=(259.95,362.15)[j],60.1
                label_x,source,mask=x0-3.5,comp+' field','Segmentation'
            else:
                x0,width=(255.9,359.4)[j],68.7
                label_x,source,mask=x0,comp+' ('+'AB'[j]+')',comp+' segmentation'
            p.text(label_x,242.0,f'{a}  {source}',6.2,True)
            p.text(label_x,315.2,f'{b}  {mask}',6.2,True)
            plates.tem(p,'1'+a,stem,x0,246.45,width,1000,'gray',crop)
            plates.tem(p,'1'+b,stem,x0,320.05,width,1000,'overlay',crop)
        p.text(341.1,278.5,'MitoNet',6.1,True,TEAL,'middle')
        p.text(341.1,286.7,'4× + 2×',5.9,False,TEAL,'middle')
        down(p,341.1,292,326,2.1)
    with p.group('quantitative-summary-K'):
        steps = [
            ('Multiscale segmentation','Combine MitoNet masks at 4× and 2× downsampling.'),
            ('Profile quality control','Remove flagged objects and screen fragments.'),
            ('Overlapping fields','Assign each centroid to the nearest field centre.'),
            ('Measurements per field','Summarise shape, counts, spacing and clustering.'),
            ('Hierarchical Bayesian models','Compare muscles and genotypes using field'),
        ]
        if profiles:
            steps[-2:] = [
                ('Profile and field measurements','Measure shape, counts, spacing and clustering.'),
                ('Hierarchical Bayesian models','Compare profiles and field summaries across'),
            ]
        if profiles and examples is not None:
            steps[-1]=('Hierarchical Bayesian models','Model profiles within images within rats.')
        for i,(title,detail) in enumerate(steps):
            y=400.7+i*25.55
            p.text(250.55,y,str(i+1),7.8,True,TEAL)
            p.text(260.25,y,title,7.6,True,TEAL,limit=174)
            p.text(261.6,y+10.1,detail,6.17,False,MUTED,limit=175)
            if i<4:
                down(p,342.5,y+12.4,y+18.0,1.35)
            else:
                end = ('muscles and genotypes in the sampled rats.' if profiles
                       else 'summaries from three rats per genotype.')
                if profiles and examples is not None:
                    end='For density, model images within rats.'
                p.text(261.6,y+18.4,end,6.17,False,MUTED,limit=174)


def down(p,x,top,bottom,lw):
    p.line(x,top,x,bottom-1.6,TEAL,lw)
    p.path([(x-lw*1.25,bottom-2.5),(x+lw*1.25,bottom-2.5),(x,bottom)],None,fill=TEAL,closed=True)


def image_label(p,x,y,letter,text,w):
    p.text(x,y,letter,8.6,True)
    p.text(x+12,y,text,7.1,True,limit=w-12)


def pooled(p,plates,charts, *, key=footer):
    for i,letter in enumerate('ABCD'):
        muscle = ('EOM','TA')[i%2]
        x = 6+i*119
        stem = f'WT_{muscle}_IMF_{3 if i<2 else 5}'
        f = plates.catalog.loc[stem]
        nx=round((1630 if i<2 else 5600)/f.nm_per_px)
        ny=round(nx*.725)
        # A–B are near-median intact profiles 0089/9 and 0007/6. Centre
        # C–D on several neighbouring profiles without clipping them.
        cx,cy = [(1932,2720),(2182,1766),(2807,2212),(1622,1690)][i]
        sx,sy = max(0,min(4096-nx,round(cx-nx/2))),max(0,min(4096-ny,round(cy-ny/2)))
        image_label(p,x,9.45,letter,muscle+' WT',111)
        plates.tem(p,'2'+letter,stem,x,13.7,112,100 if i<2 else 300,crop=(sx,sy,nx,ny))
    p.text(6,105.6,'Scale bars in A–B, 100 nm and C–D, 300 nm.',6.35,False,MUTED)
    p.text(W-6,105.6,'WT, pooled SS and IMF',6.55,True,INK,'end')
    for i,c in enumerate('EFGHI'):
        charts.draw(p,c,126.5 if i==4 else 6+(i%2)*241,116+128*(i//2),229,118)
    key(p)


def regional(p,plates,charts, *, key=footer):
    p.text(6,10,'A',8.8,True)
    for j,(comp,tag,stem) in enumerate([('SS','Subsarcolemmal','WT_EOM_SS_3'),
                                        ('IMF','Intermyofibrillar','WT_EOM_IMF_1')]):
        x=13+239*j
        p.text(x+111,10,f'{tag} ({comp})',7.45,True,INK,'middle')
        for k,view in enumerate(['gray','overlay']):
            plates.tem(p,'3A-'+comp,stem,x+113*k,15,109,1000,view)
    p.text(13,135,'WT EOM fields and matching segmentation overlays. Scale bars, 1 µm.',6.35,False,MUTED)
    p.text(W-7,135,'WT by compartment',6.55,True,INK,'end')
    for i,c in enumerate('BCDE'):
        charts.draw(p,c,6+(i%2)*241,147+(i//2)*177,229,168)
    key(p)


def comparison_key(p,y):
    with p.group('comparison-key'):
        for i,(gen,muscle) in enumerate([('WT','EOM'),('DMD','EOM'),('WT','TA'),('DMD','TA')]):
            x=6+77*i
            for k,color in enumerate(PALETTE[gen,muscle]):
                p.line(x+k*4,y-2.4,x+(k+1)*4,y-2.4,color,5.9)
            p.text(x+15.2,y,f'{muscle} {gen}',6.35,True)
        p.text(W-6,y,'Scale bars, 400 nm',6.35,False,MUTED,'end')
    p.line(6,y+5.1,W-6,y+5.1,'#b7c3ca',.37)


def disease(p,plates,charts, *, key=footer):
    if p.n==4:
        names=['WT_EOM_SS_4','WT_EOM_IMF_4','DMD_EOM_SS_2','DMD_EOM_IMF_2',
               'WT_TA_SS_2','WT_TA_IMF_4','DMD_TA_SS_3','DMD_TA_IMF_2']
        for i,stem in enumerate(names):
            genotype,muscle,comp,_=stem.split('_')
            letter=chr(65+i)
            x,y=16.5+119*(i%4),13.3+83.4*(i//4)
            image_label(p,x,y-4.1,letter,f'{muscle} {genotype} · {comp}',91)
            f=plates.catalog.loc[stem]
            a,b = (512,2970) if stem=='DMD_TA_IMF_2' else (f.crop_x,f.crop_y)
            plates.tem(p,'4'+letter,stem,x,y,91,400,crop=(a,b,f.crop_w,f.crop_h))
        comparison_key(p,177)
        start,step,letters=187,104,'IJKLMN'
    else:
        for i,stem in enumerate(['WT_TA_SS_6','DMD_TA_SS_1','WT_EOM_SS_6','DMD_EOM_SS_1']):
            genotype,muscle,comp,_=stem.split('_')
            letter=chr(65+i)
            x=6+119*i
            image_label(p,x,10,letter,f'{muscle} {genotype} · {comp}',111)
            plates.tem(p,'5'+letter,stem,x,14.4,111,400,dpi=550)
        comparison_key(p,137)
        start,step,letters=149,175,'EFGH'
    for i,c in enumerate(letters):
        charts.draw(p,c,312 if i%2 else 6,start+(i//2)*step,164 if i%2 else 296,step-5)
    key(p)


def main():
    for name in ['Figures','Editable','Sources']:
        (DEST/name).mkdir(exist_ok=True,parents=True)
    copy = DEST/'Manuscript_TEM_EOM_M1_draft.docx'
    # Never overwrite manuscript text, even if a future version of the draft changes.
    if not copy.exists():
        shutil.copyfile(OLD_DOC,copy)
    plates, charts = Plates(),Charts()
    merged = pdf.PdfDocument.new()
    for i,title in enumerate(TITLES,1):
        p = Page(i,DEST,title)
        if i==1:
            workflow(p,plates)
        elif i==2:
            pooled(p,plates,charts)
        elif i==3:
            regional(p,plates,charts)
        else:
            disease(p,plates,charts)
        p.save()
        with pdf.PdfDocument(p.pdf) as src:
            merged.import_pages(src)
    merged.save(DEST/'Main_figures_M1.pdf')
    merged.close()
    plates.save()
    charts.save(DEST/'Sources')


if __name__ == '__main__':
    main()
