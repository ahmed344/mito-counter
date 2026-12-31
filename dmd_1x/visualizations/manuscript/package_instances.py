"""Verify artwork and assemble the separate M1 instance-level archive."""
from contextlib import closing
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import pypdfium2 as pdf

from . import build
from .instance_figures import (
    ROOT, DEST, SOURCE, WORD, MAIN, SUPP, COMBINED, PAGES, filename, fits, mark,
)
from .vector import MM


def artwork(n, page, split, data):
    svg = ET.parse(DEST/"Editable"/(filename(n)+".svg"))
    groups = {g.attrib["id"]:g for g in svg.findall(".//{*}g")}
    assert len(groups)==len(svg.findall(".//{*}g"))
    assert np.allclose(page.get_size(),[170*MM,(195 if n==1 else 185)*MM])
    image = page.render(scale=2).to_numpy().copy()
    assert np.array_equal(image,split.render(scale=2).to_numpy())
    with pdf.PdfDocument(DEST/"Figures"/(filename(n)+".pdf")) as single:
        assert len(single)==1
        assert np.array_equal(image,single[0].render(scale=2).to_numpy())
    if isinstance(n,int):
        baseline = ET.parse(build.DEST/"Editable"/f"Figure_{n}_M1.svg")
        # Compare all embedded artwork, crops, coordinates and scale bars.
        original = [g for g in baseline.findall(".//{*}g") if g.attrib["id"].startswith(("TEM-","initial-"))]
        assert original
        for g in original:
            assert ET.tostring(groups[g.attrib["id"]])==ET.tostring(g)
        with pdf.PdfDocument(build.DEST/"Figures"/f"Figure_{n}_M1.pdf") as old:
            old_page = old[0]
            old_images = [x for x in old_page.get_objects() if x.type==3]
            new_images = [x for x in page.get_objects() if x.type==3]
            assert len(new_images)==len(old_images)==len(original)
            for a,b in zip(old_images,new_images,strict=True):
                assert np.allclose(a.get_bounds(),b.get_bounds())
                np.testing.assert_array_equal(a.get_bitmap().to_numpy(),b.get_bitmap().to_numpy())
    expected = data[data.panel.str.startswith(str(n))]
    assert len(expected)==sum(k.startswith("contrast-") for k in groups)
    if n==1:
        return
    with closing(page.get_textpage()) as text:
        for panel,block in expected.groupby("panel"):
            hdr=groups["panel-"+panel].findall("{*}text")
            unit="Profiles" if block.iloc[0].level=="instance" else "Images"
            assert hdr[0].text==panel[-1] and hdr[1].text.startswith(unit)
            for j,r in enumerate(block.itertuples(),1):
                g = groups[f"contrast-{panel}-{j}"]
                symbol = g.find("{*}text")
                assert symbol.text==mark(r)
                x,y = float(symbol.get("x")),page.get_height()-float(symbol.get("y"))
                extracted=text.get_text_bounded(x-10,y-1.6,x+10,y+6.6)
                assert "".join(extracted.split())=="".join(mark(r).split()),(r.id,extracted,mark(r))
                assert len(g.findall("{*}g"))==2
                for v in g.findall("{*}g"):
                    assert len(v.findall("{*}circle"))==2
                    assert len(v.findall("{*}polygon"))==6
    print(filename(n),len(expected),"brackets checked in PDF and SVG")


def main():
    assert build.digest(DEST/WORD)==build.digest(build.DEST/WORD)==build.digest(build.OLD_DOC)
    assert build.digest(SOURCE/"Micrographs.csv")==build.digest(build.DEST/"Sources/Micrographs.csv")
    current=fits()
    saved=pd.read_csv(SOURCE/"M1_comparisons.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(saved,current,check_dtype=False)
    assert current.review.sum()==20 and (current.symbol.eq("*")!=current.image_symbol.eq("*")).sum()==17
    with pdf.PdfDocument(DEST/COMBINED) as combined, pdf.PdfDocument(DEST/MAIN) as main_pdf, \
            pdf.PdfDocument(DEST/SUPP) as supp_pdf:
        assert (len(combined),len(main_pdf),len(supp_pdf))==(9,5,4)
        for i,n in enumerate(PAGES):
            artwork(n,combined[i],main_pdf[i] if i<5 else supp_pdf[i-5],current)
    paths = [WORD,COMBINED,MAIN,SUPP,"Sources/README.md","Sources/M1_comparisons.csv",
             "Sources/Micrographs.csv","Sources/M1_plotted_observations.csv"]
    for n in PAGES:
        paths.extend([f"Figures/{filename(n)}.pdf",f"Editable/{filename(n)}.svg"])
    output=ROOT/"Manuscript_M1_instance.zip"
    tmp=output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in paths:
            z.write(DEST/name,"Manuscript_M1_instance/"+name)
    with zipfile.ZipFile(tmp) as z:
        assert len(z.infolist())==len(paths) and z.testzip() is None
        for name in paths:
            assert z.read("Manuscript_M1_instance/"+name)==(DEST/name).read_bytes()
    tmp.replace(output)
    print("Verified",output,len(paths),"files including the unchanged Word draft")


if __name__=="__main__":
    main()
