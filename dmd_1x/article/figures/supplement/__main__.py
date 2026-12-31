"""Draw all 133 comparisons for the main outcomes using the fitted equal-rat estimands.

The PDF and editable SVGs use the same plotting primitives.
"""

import argparse
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
from matplotlib import font_manager
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from ...tables import OUTCOMES, contrast_plan, display, marker

if not __debug__:
    raise RuntimeError("Enable assertions for figure checks")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--input", type=Path, required=True, help="Supplementary_values.csv"
)
parser.add_argument(
    "--output",
    type=Path,
    required=True,
    help="New destination for PDF, editable SVGs and legends",
)
args = parser.parse_args()
out = args.output
svg_dir = out / "Editable"
for font, file in [
    ("R", "DejaVuSans"),
    ("B", "DejaVuSans-Bold"),
    ("T", "DejaVuSerif-Bold"),
]:
    p = Path(font_manager.findfont("DejaVu Sans")).parent / (file + ".ttf")
    pdfmetrics.registerFont(TTFont(font, str(p)))

keys = list(OUTCOMES)
names = [x.name for x in OUTCOMES.values()]
rows = pd.read_csv(args.input, keep_default_na=False, float_precision="round_trip")
expected = [
    (page, metric, kind, stratum)
    for metric in keys
    for page, kind, stratum, _ in contrast_plan()
]
expected.sort(key=lambda t: t[0])
actual = list(
    rows[["figure", "metric", "contrast", "stratum"]].itertuples(index=False, name=None)
)
if actual != expected:
    raise ValueError(
        "Check the 133 contrast labels and their order in Supplementary_values.csv"
    )
for r in rows.itertuples():
    if (
        r.marker != marker(r.hdi_low, r.hdi_high, r.probability_of_direction)
        or r.display != display(r.median, r.hdi_low, r.hdi_high, r.metric)
        or (r.outcome, r.unit) != OUTCOMES[r.metric][:2]
    ):
        raise ValueError(f"Inconsistent label for {r.metric} {r.stratum}")
out.mkdir(exist_ok=False, parents=True)
pages = {
    1: (
        "Genotype differences",
        "DMD − WT in each muscle and compartment. Positive values indicate higher measurements in DMD.",
        ["genotype"],
    ),
    2: (
        "Muscle differences",
        "TA − EOM in each genotype and compartment. Positive values indicate higher measurements in TA.",
        ["muscle"],
    ),
    3: (
        "Compartment differences",
        "IMF − SS in each muscle and genotype. Positive values indicate higher measurements in IMF.",
        ["compartment"],
    ),
    4: (
        "Genotype × compartment and the three-way interaction",
        "The DMD − WT change in the IMF − SS difference is shown for each muscle, then compared across muscles.",
        ["genotype_compartment", "three_way"],
    ),
    5: (
        "Genotype × muscle and muscle × compartment",
        "The first two rows compare TA − EOM between genotypes. The next two compare IMF − SS between muscles.",
        ["genotype_muscle", "muscle_compartment"],
    ),
}
notes = {
    1: "WT denotes wild type and DMD denotes dystrophin-deficient rats. EOM is extraocular muscle and TA is tibialis anterior. SS and IMF denote subsarcolemmal and intermyofibrillar mitochondria.",
    2: "The muscle difference pairs tibialis anterior (TA) and extraocular muscle (EOM) in each rat. SS and IMF denote subsarcolemmal and intermyofibrillar mitochondria.",
    3: "Each rat contributes both compartments. IMF denotes intermyofibrillar and SS denotes subsarcolemmal mitochondria. EOM is extraocular muscle and TA is tibialis anterior.",
    4: "Within each muscle, subtract the WT compartment difference from the DMD compartment difference. For the three-way interaction, subtract the result in EOM from the result in TA.",
    5: "Genotype × muscle is the TA − EOM difference in DMD minus that in WT. Muscle × compartment is the IMF − SS difference in TA minus that in EOM.",
}
ids = {
    1: "Muscle and compartment",
    2: "Genotype and compartment",
    3: "Muscle and genotype",
    4: "Comparison",
    5: "Interaction",
}
guide = "Points mark posterior medians. Bars show 95% highest-density intervals (HDIs). Each rat has equal weight within its genotype. Each outcome has its own scale centred on zero."
symbols = "An asterisk (*) marks a 95% HDI excluding zero. If the HDI includes zero, † marks a probability of direction of at least 90%, and ns marks a lower probability."
W, H = 752, 978
L, R = 32, W - 32
ink = "#172F41"
body = "#344D5F"
dim = "#4B6472"
teal = "#00695B"
light = "#F3F6F8"
border = "#C6D5DD"
white = "#FFFFFF"
zero = "#91A3AE"
x1, x2 = 229, 455
mid = (x1 + x2) / 2
labels = []
legend = []
dest = out / "Supplementary_forest_plots.pdf"
buf = dest.with_suffix(".tmp")
pdf = canvas.Canvas(str(buf), pagesize=(W, H), pageCompression=1, invariant=1)
pdf.setTitle("Supplementary figures | Mitochondrial morphology")
pdf.setAuthor("Mitochondrial morphology study")


def coord(v):
    return f"{v:.6f}".rstrip("0").rstrip(".")


def element(tag, **attrs):
    return ET.SubElement(
        group,
        tag,
        {
            k.replace("_", "-"): coord(v) if isinstance(v, (float, int)) else v
            for k, v in attrs.items()
        },
    )


def width(s, size, font="R"):
    return pdfmetrics.stringWidth(s, font, size)


def text(x, y, s, size=10, col=body, font="R", pos="left", limit=None):
    if limit:
        size = min(size, size * limit / max(0.1, width(s, size, font)))
    assert size >= 8.25, (s, size)
    w = width(s, size, font)
    start = x - (w if pos == "right" else w / 2 if pos == "center" else 0)
    assert start >= 15 and start + w <= W - 15 and 10 <= y <= H - 10, (s, start, w, y)
    for page, u, v, tw, fs, other in reversed(labels):
        if page != n:
            break
        assert (
            abs(v - y) > 0.74 * min(size, fs)
            or min(start + w, u + tw) - max(start, u) <= 0.15
        ), (s, other)
    labels.append((n, start, y, w, size, s))
    pdf.setFillColor(HexColor(col))
    pdf.setFont(font, size)
    pdf.drawString(start, H - y, s)
    e = element(
        "text",
        x=start,
        y=y,
        fill=col,
        font_size=size,
        font_family="DejaVu Serif, serif" if font == "T" else "DejaVu Sans, sans-serif",
        font_weight="bold" if font != "R" else "normal",
        textLength=w,
        lengthAdjust="spacingAndGlyphs",
    )
    e.text = s


def box(x, y, w, h, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H - y - h, w, h, fill=1, stroke=0)
    element("rect", x=x, y=y, width=w, height=h, fill=color)


def line(x, y, u, v, col=border, w=0.6):
    pdf.setStrokeColor(HexColor(col))
    pdf.setLineWidth(w)
    pdf.line(x, H - y, u, H - v)
    element("line", x1=x, y1=y, x2=u, y2=v, stroke=col, stroke_width=w)


def para(s, y):
    words = ""
    for word in s.split():
        trial = (words + " " + word).lstrip()
        if width(trial, 9.7) > R - L:
            text(L, y, words, 9.7)
            y += 13
            words = word
        else:
            words = trial
    text(L, y, words, 9.7)
    return y + 13


def scale(a):
    base = 10 ** math.floor(math.log10(a))
    for k in [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]:
        val = round(base * k, 8)
        if val >= a:
            return int(val) if int(val) == val else val
    raise AssertionError(a)


def interval(cy, r, lim):
    a, b, c = r.hdi_low, r.median, r.hdi_high
    assert -lim <= a <= b <= c <= lim

    def tx(v):
        return mid + v / lim * (x2 - x1) / 2

    line(tx(a), cy, tx(c), cy, teal, 1.45)
    for end in (a, c):
        line(tx(end), cy - 2.5, tx(end), cy + 2.5, teal, 1.12)
    pdf.setFillColor(HexColor(teal))
    pdf.circle(tx(b), H - cy, 3.35, fill=1, stroke=0)
    element("circle", cx=tx(b), cy=cy, r=3.35, fill=teal)


def axis(y, lim):
    line(x1, y, x2, y, border, 0.6)
    for xx, s in [(x1, "−" + str(lim)), (mid, "0"), (x2, "+" + str(lim))]:
        line(xx, y - 2, xx, y + 2, dim, 0.7)
        text(xx, y + 10.2, s, 8.35, dim, "R", "center")


def left_label(r):
    if n == 4:
        return (
            "Within " + r.stratum
            if r.contrast == "genotype_compartment"
            else "TA − EOM  (three-way)"
        )
    if n == 5:
        return (
            "Genotype × muscle in "
            if r.contrast == "genotype_muscle"
            else "Muscle × compartment in "
        ) + r.stratum
    return r.stratum


for n, (title, sub, kinds) in pages.items():
    page = "S" + str(n)
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "version": "1.1",
            "width": f"{W}pt",
            "height": f"{H}pt",
            "viewBox": f"0 0 {W} {H}",
            "xml:space": "preserve",
        },
    )
    ET.SubElement(svg, "title").text = "Figure " + page + ". " + title
    ET.SubElement(svg, "desc").text = sub + " " + guide
    group = ET.SubElement(svg, "g", id="heading")
    element("rect", width=W, height=H, fill=white)
    pdf.bookmarkPage(page)
    pdf.addOutlineEntry(page + "   " + title, page, level=0)
    box(L, 20, 17, 5, teal)
    text(L + 26, 28, "SUPPLEMENTARY FIGURE   " + page, 10, teal, "B")
    text(
        R, 28, "3 WT and 3 DMD rats   /   Equal weight per rat", 9.8, dim, "B", "right"
    )
    line(L, 40, R, 40, teal, 1.3)
    text(L, 71, title, 23, ink, "T", limit=R - L)
    text(L, 94, sub, 11, body, limit=R - L)
    box(L, 108, R - L, 24, ink)
    text(L + 6, 124, ids[n], 10, white, "B")
    text(mid, 124, "Difference", 10, white, "B", "center")
    text(580, 124, "Median  [95% HDI]", 10, white, "B", "center")
    top = 135
    bottom = 852
    block = (bottom - top) / len(keys)
    for j, key in enumerate(keys):
        group = ET.SubElement(svg, "g", id=key)
        data = rows[(rows.metric == key) & rows.contrast.isin(kinds)]
        assert len(data) == (3 if n == 4 else 4)
        assert data.contrast.unique().tolist() == kinds
        unit = data.unit.iloc[0]
        name = names[j]
        y = top + j * block
        step = (block - 33) / len(data)
        if j % 2 == 1:
            box(L, y, R - L, block, light)
        line(L, y, R, y)
        text(
            L + 6, y + 14.5, name + ("  (" + unit + ")" if unit else ""), 11.2, ink, "B"
        )
        lim = scale(abs(data[["hdi_low", "hdi_high"]].values).max())
        line(mid, y + 18, mid, y + block - 13, zero, 0.85)
        axis(y + block - 13, lim)
        for i, r in enumerate(data.itertuples()):
            group = ET.SubElement(
                svg[-1],
                "g",
                id=f"{key}_{i + 1}",
                attrib={"data-contrast": r.contrast, "data-stratum": r.stratum},
            )
            cy = y + 18 + (i + 0.5) * step
            rr = left_label(r)
            text(L + 9, cy + 3.8, rr, 10.55, body, "R", limit=172)
            interval(cy, r, lim)
            val = r.display
            text(580, cy + 3.8, val, 11.3, ink, "R", "center", limit=199)
            ch = r.marker
            text(
                700,
                cy + (6 if ch == "*" else 3.8),
                ch,
                14 if ch == "*" else 11.2,
                teal if ch != "ns" else dim,
                "B",
                "center",
            )
    group = ET.SubElement(svg, "g", id="legend")
    line(L, 856, R, 856, teal, 1)
    for xx, ch, txt in [
        (L, "*", "95% HDI excludes zero"),
        (214, "†", "HDI includes zero, pd ≥ 90%"),
        (471, "ns", "HDI includes zero, pd < 90%"),
    ]:
        text(
            xx,
            878 if ch == "*" else 876,
            ch,
            13 if ch == "*" else 10.5,
            teal if ch != "ns" else dim,
            "B",
        )
        text(xx + (21 if ch == "ns" else 14), 876, txt, 9.8, body)
    y1 = para(
        "Each point marks the posterior median. Bars span the 95% highest-density interval (HDI). The probability of direction (pd) is the larger posterior probability on either side of zero. Each outcome has its own horizontal scale.",
        897,
    )
    y2 = para(notes[n], y1 + 5)
    assert y2 <= 956, (page, y2)
    svg_dir.mkdir(exist_ok=True, parents=True)
    ET.indent(svg)
    ET.ElementTree(svg).write(
        svg_dir / f"Figure_{page}.svg", encoding="utf-8", xml_declaration=True
    )
    pdf.showPage()
    legend.append("## Figure " + page + ". " + title + "\n\n" + sub + " " + notes[n])
pdf.save()


def validate(file):
    doc = PdfReader(file)
    assert len(doc.pages) == 5 and len(doc.outline) == 5
    for i, p in enumerate(doc.pages, 1):
        content = p.extract_text()
        items = [t.strip() for t in content.splitlines()]
        part = rows[rows.figure == "S" + str(i)]
        assert pages[i][0] in content
        for nm in names:
            assert nm in content, nm
        for val in part.display:
            assert val in content, (i, val)
        for symbol in ("*", "†", "ns"):
            assert items.count(symbol) == (part.marker == symbol).sum() + 1, (i, symbol)
        assert "−0.000]" not in content and "+0.000]" not in content


validate(buf)
buf.replace(dest)
(out / "Supplementary_legends.md").write_text(
    "# Supplementary figure legends\n\n"
    + guide
    + " "
    + symbols
    + "\n\n"
    + "\n\n".join(legend)
    + "\n"
)
print(
    "Checked 5 figures and 133 comparisons.",
    rows.marker.value_counts().to_dict(),
    len(labels),
    "text elements",
)
print(dest)
