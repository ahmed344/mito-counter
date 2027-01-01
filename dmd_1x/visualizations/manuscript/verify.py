"""Audit the figure exports against the saved original traces, TEM files and artwork."""
from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import pypdfium2 as pdf
import tifffile

from dmd_1x.pipeline.dataset import inventory_path

from .build import ASSETS, DEST, OLD_DOC, OLD_FIG, ROOT, digest
from .graphs import DATA, SHORT
from .vector import MM

SOURCE = DEST/'Sources'


def check_traces():
    fits = pd.read_csv(SOURCE/'M1_comparisons.csv')
    plotted = pd.read_csv(SOURCE/'M1_plotted_fields.csv', dtype={'image':str})
    original = pd.read_csv(DATA/'tables/extended_summary.csv').set_index('id')
    assert set(plotted.id)==set(fits.id) and len(fits)==43
    for r in fits.itertuples():
        trace = Path(original.loc[r.id,'trace_path'])
        done = json.loads(trace.with_name('complete.json').read_text())
        assert done['job']['id']==r.id
        assert digest(trace)==done['sha256']
        result = done['result']
        subset = plotted.loc[plotted.id==r.id].set_index('image')
        assert subset.index.is_unique and len(subset)==r.n_obs_A+r.n_obs_B
        with h5py.File(trace,'r') as f:
            values = f['observed_data/observed_metric'][:]*result['positive_scale']+result['positive_offset']
            labels = f['constant_data/image'].asstr()[:]
            if 'image_idx_obs' in f['constant_data']:
                labels = labels[f['constant_data/image_idx_obs'][:]]
            field_codes = [s.rsplit('__',1)[1] for s in labels]
            assert set(field_codes)==set(subset.index) and len(labels)==len(subset)
            np.testing.assert_allclose(subset.loc[field_codes,'value'],values,rtol=1e-10,atol=1e-11)
            for s in labels:
                group,rat,compartment,field = s.split('__')
                row = subset.loc[field]
                assert row.Block==int(rat) and row.region==SHORT[compartment]
                assert group==result['wt_label' if row.group=='A' else 'ko_label']
                assert SHORT[group]==(row.muscle if r.contrast=='TA - EOM' else row.genotype)
            delta = f['posterior/delta_median_response'][:].ravel()
            assert np.isclose(np.median(delta), r.delta)
            assert np.isclose(max((delta<0).mean(),(delta>0).mean())*100,r.pd_percent)
            assert np.allclose([r.HDI_low,r.HDI_high],
                               [result['delta_median_hdi_low'],result['delta_median_hdi_high']])
            assert int(f['sample_stats/diverging'][:].sum())==r.divergences
    print(len(fits),'original traces,',len(plotted),'plotted records,',plotted.image.nunique(),'unique fields.')


def check_microscopy(rows):
    inventory = pd.read_csv(inventory_path(DATA.parent/'inputs'),sep='\t').set_index('id')
    overlap = pd.read_csv(DATA.parent/'inputs/overlaps.tsv',sep='\t').query('accept==1')
    assert len(rows)==26 and rows.field_id.nunique()==22
    assert not set(rows.field_id).intersection(set(overlap.a)|set(overlap.b))
    for r in rows.itertuples():
        source = inventory.loc[r.field_id]
        assert source.group==r.muscle+'_'+r.genotype and source.compartment==r.compartment
        assert source.number==int(r.sample[1:]) and source.mag==4800
        assert r.dm3==source.path and source.sha256==r.dm3_sha256
        assert digest(Path('data/DMD_1X/RAW')/r.dm3)==source.sha256
        assert digest(Path(r.native))==r.native_sha256 and digest(Path(r.labels))==r.labels_sha256
        assert digest(ASSETS/r.file)==r.image_sha256
        assert np.isclose(r.bar_pt/r.w_pt * r.width_px * source.nm,r.bar_nm)
        assert np.isclose(r.width_px/r.height_px,r.w_pt/r.h_pt)
        native = tifffile.imread(r.native)
        labels = tifffile.imread(r.labels)
        image = np.array(Image.open(ASSETS/r.file))
        if r.view=='gray':
            assert np.array_equal(image,native)
        else:
            assert np.array_equal(np.any(image!=native[:,:,None],axis=-1),labels>0)
        if r.panel in ('2A','2B'):
            obj = 9 if r.panel=='2A' else 6
            cropped = labels[r.y_px:r.y_px+r.height_px,r.x_px:r.x_px+r.width_px]
            assert set(np.unique(cropped))=={0,obj}
            assert np.sum(cropped==obj)==np.sum(labels==obj)
    print('All displayed TEM images, masks, group assignments and calibrations verified.')


def check_page(doc, i, rows, fits):
    path = f'Figure_{i}_M1'
    single = DEST/'Figures'/f'{path}.pdf'
    svg = ET.parse(DEST/'Editable'/f'{path}.svg')
    groups = {g.attrib['id']:g for g in svg.findall('.//{*}g')}
    assert single.stat().st_size<10_000_000
    with pdf.PdfDocument(single) as alone:
        assert len(alone)==1
        page = doc[i-1]
        assert np.allclose(page.get_size(), [170*MM,(195 if i==1 else 185)*MM])
        assert np.array_equal(page.render(scale=2).to_numpy(),alone[0].render(scale=2).to_numpy())
        rasters = [obj for obj in page.get_objects() if obj.type==3]
        images = svg.findall('.//{*}image')
        assert len(rasters)==len(images)==len(rows)+(i==1)
        if i==1:
            with pdf.PdfDocument(OLD_FIG) as previous:
                pg = previous[0]
                obj, = [o for o in pg.get_objects() if o.type==3]
                original = obj.get_bitmap().to_pil().crop((10,930,988,2495))
                assert np.array_equal(rasters.pop(0).get_bitmap().to_pil(),original)
                assert np.array_equal(decode(images.pop(0)),original)
        for obj,im,r in zip(rasters,images,rows.itertuples(),strict=True):
            bounds = obj.get_bounds()
            assert np.allclose(bounds,[r.x_pt,page.get_height()-r.y_pt-r.h_pt,
                                       r.x_pt+r.w_pt,page.get_height()-r.y_pt],atol=.0002)
            assert min(r.embedded_width/r.w_pt,r.embedded_height/r.h_pt)*72>=350
            xy = (r.x_px,r.y_px,r.x_px+r.width_px,r.y_px+r.height_px)
            with Image.open(ASSETS/r.file) as source:
                expected = source.crop(xy).resize((r.embedded_width,r.embedded_height),Image.Resampling.LANCZOS)
            assert np.array_equal(expected,obj.get_bitmap().to_pil()) and np.array_equal(expected,decode(im))
            g = groups[f'TEM-{r.panel}-{r.view}']
            bar = g.findall('{*}polyline')[-1]
            x1,x2 = (float(pt.split(',')[0]) for pt in bar.attrib['points'].split())
            assert np.isclose(x2-x1,r.bar_pt,atol=.0011)
        for panel,block in fits.groupby('panel'):
            for j,row in enumerate(block.itertuples(),1):
                g = groups[f'contrast-{panel}-{j}']
                assert g.find('{*}text').text==row.symbol+(' ‡' if row.fit_status=='warn' else '')
                assert len(g.findall('{*}g'))==2
        print(f'{path} matches source pixels, SVG, page dimensions and combined PDF.')


def decode(element):
    uri = element.attrib['{http://www.w3.org/1999/xlink}href']
    return Image.open(BytesIO(b64decode(uri.split(',',1)[1])))


def main():
    rows = pd.read_csv(SOURCE/'Micrographs.csv')
    fits = pd.read_csv(SOURCE/'M1_comparisons.csv')
    check_traces()
    check_microscopy(rows)
    with pdf.PdfDocument(DEST/'Main_figures_M1.pdf') as doc:
        assert len(doc)==5
        for i in range(1,6):
            check_page(doc,i,rows[rows.panel.str.startswith(str(i))],fits[fits.panel.str.startswith(str(i))])
    print('Draft DOCX matches old source:',digest(OLD_DOC)==digest(DEST/'Manuscript_TEM_EOM_M1_draft.docx'))


def package():
    """Package only the specified deliverables, leaving future user additions alone."""
    names = ['Manuscript_TEM_EOM_M1_draft.docx','Main_figures_M1.pdf','Sources/README.md',
             'Sources/Micrographs.csv','Sources/M1_comparisons.csv','Sources/M1_plotted_fields.csv']
    for i in range(1,6):
        names.extend([f'Figures/Figure_{i}_M1.pdf',f'Editable/Figure_{i}_M1.svg'])
    output = ROOT/'Manuscript_M1.zip'
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(DEST/name,'Manuscript_M1/'+name)
    with zipfile.ZipFile(output) as z:
        assert len(z.infolist())==len(names) and z.testzip() is None


if __name__ == '__main__':
    main()
