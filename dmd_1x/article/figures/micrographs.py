"""Rebuild the annotated workflow and field montage using native TEM and label images."""

import base64
import hashlib
import io
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
import pandas as pd
import pypdf
from PIL import Image

from dmd_1x.visualizations.manuscript.fields import paint
from dmd_1x.visualizations.manuscript.vector import INK, MUTED, W

from .charts import COL, COLORS, X
from .examples import pixel_source

TEAL = "#006d65"


def workflow_bitmap(path):
    """Only the legacy composite on the left of Figure 1 is copied from external artwork."""
    if path.is_dir():
        candidates = [
            path / sub / "Editable" / "Figure_1.svg"
            for sub in ("", "Main", "DMD_manuscript_and_figures/Main")
        ]
        path = next((x for x in candidates if x.is_file()), path / "Main_figures.pdf")
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            (item,) = [
                name for name in archive.namelist() if name.endswith("Editable/Figure_1.svg")
            ]
            content = archive.read(item)
    elif path.suffix.lower() == ".svg":
        content = path.read_bytes()
    elif path.suffix.lower() == ".pdf":
        photos = pypdf.PdfReader(path).pages[0].images
        (image,) = [img.image for img in photos if img.image.size in [(978, 1565), (1953, 2632)]]
        return image if image.size == (978, 1565) else image.crop((10, 930, 988, 2495))
    else:
        raise ValueError("Supply the workflow SVG, PDF, article ZIP or its Main folder")
    svg = ET.fromstring(content)
    field = svg.find(".//{*}g[@id='initial-workflow-C-D-E-F-K']/{*}image")
    if field is None:
        raise ValueError("Figure 1 workflow artwork missing")
    uri = field.attrib["{http://www.w3.org/1999/xlink}href"]
    image = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert image.size == (978, 1565)
    return image


class Photos:
    def __init__(self, study, measurements):
        self.study = study
        self.instances = pd.read_csv(
            measurements / "measurements.csv", float_precision="round_trip"
        )
        self.fields = (
            pd.read_csv(measurements / "fields.csv").query("view=='primary'").set_index("field_id")
        )
        self.records = []

    def tem(self, p, panel, fid, x, y, w, bar_nm, view, crop, dpi, stem):
        field = self.fields.loc[fid]
        gray, labels, meta = pixel_source(self.study, fid)
        assert meta["path"] == field.path
        nm = float(meta["nm"])
        if view == "overlay":
            profiles = self.instances.loc[self.instances.field_id == fid]
            assert len(profiles) == field.raw_count and np.allclose(profiles.nm, nm)
            assert set(profiles.Id) == set(np.unique(labels)) - {0}
            data = cv2.cvtColor(paint(gray, labels, profiles), cv2.COLOR_BGR2RGB)
        else:
            data = gray
        a, b, nx, ny = crop
        assert 0 <= a <= 4096 - nx and 0 <= b <= 4096 - ny
        sub = Image.fromarray(data[b : b + ny, a : a + nx])
        h = w * ny / nx
        width = min(nx, round(w * dpi / 72))
        if width < nx:
            sub = sub.resize((width, round(width * ny / nx)), Image.Resampling.LANCZOS)
        length = w * bar_nm / nm / nx
        alt = f"{panel}  {stem}  {view}  field {fid:04d}  {bar_nm} nm"
        with p.group(f"TEM-{panel}-{view}"):
            p.image(sub, x, y, w, h, alt)
            x1, y1 = x + w - min(4, w * 0.03), y + h - min(4, w * 0.037)
            pad, lw = (0.56, 2.35) if p.n == 2 else (0.34, 1.9)
            p.line(x1 - length - pad, y1, x1 + pad, y1, "#11161b", lw)
            p.line(x1 - length, y1, x1, y1, "#ffffff", 1.23)
        self.records.append(
            {
                "panel": panel,
                "view": view,
                "field_id": fid,
                "nm_per_pixel": nm,
                "bar_nm": bar_nm,
                "bar_pt": length,
                "x_px": a,
                "y_px": b,
                "width_px": nx,
                "height_px": ny,
                "crop_sha256": hashlib.sha256(sub.tobytes()).hexdigest(),
            }
        )


def down(p, x, top, bottom, lw):
    p.line(x, top, x, bottom - 1.6, TEAL, lw)
    p.path(
        [(x - lw * 1.25, bottom - 2.5), (x + lw * 1.25, bottom - 2.5), (x, bottom)],
        None,
        fill=TEAL,
        closed=True,
    )


def workflow(p, photos, artwork):
    left = workflow_bitmap(artwork)
    with p.group("initial-workflow-C-D-E-F-K"):
        p.canvas.saveState()
        clip = p.canvas.beginPath()
        clip.rect(0, 0, 482, 553)
        clip.rect(64, 114.2, 160, 8.1)
        p.canvas.clipPath(clip, stroke=0, fill=0, fillMode=0)
        p.image(
            left,
            42.15,
            196.98,
            978 * 72 / 350,
            1565 * 72 / 350,
            "Initial workflow development and left branch of K",
        )
        p.canvas.restoreState()
        p.canvas.setFillColor("#363f46")
        p.canvas.setFont("DejaVuSans", 6.35)
        p.canvas.drawString(65.85, 116.03, "Inverse Otsu thresholding, closing and opening")
        p.text(41.55, 398.1, "K", 8.05, True)
    panels = [
        ("IMF", 416, "WT_EOM_IMF_2", (810, 1930, 2048, 1750)),
        ("SS", 457, "WT_EOM_SS_0457", (0, 0, 2048, 1750)),
    ]
    labels = ["Intermyofibrillar (IMF)", "Subsarcolemmal (SS)"]
    for j, (comp, fid, stem, crop) in enumerate(panels):
        x = (54.2, 250.55)[j]
        assert photos.fields.loc[fid, "compartment"] == comp
        p.text(x, 16.3, "AB"[j] + "  " + labels[j], 8.85, True, limit=184.15)
        photos.tem(p, "1" + "AB"[j], fid, x, 22.4, 184.15, 1000, "gray", crop, 520, stem)
    p.text(54.2, 190.6, "WT EOM at 4800×. Scale bars in A–B and G–J, 1 µm.", 6.55, False, MUTED)
    with p.group("quantitative-workflow"):
        x = 250.55
        p.path(
            [(x, 201.65), (434.7, 201.65), (434.7, 386.35), (x, 386.35)],
            "#82b2ad",
            0.6,
            closed=True,
        )
        p.text(256.5, 216.0, "Final quantitative workflow", 7.95, True, TEAL, limit=174)
        p.text(256.5, 226.9, "498 fields at 4800× across both muscles", 6.2, False, MUTED)
        p.text(256.5, 234.5, "Same fields and crops as in A and B", 6.2, False, MUTED, limit=175)
        for j, (comp, fid, stem, crop) in enumerate(panels):
            a, b = "GH"[j], "IJ"[j]
            x0, width = (255.9, 359.4)[j], 68.7
            p.text(x0, 242.0, f"{a}  {comp} ({'AB'[j]})", 6.2, True)
            p.text(x0, 315.2, f"{b}  {comp} segmentation", 6.2, True)
            photos.tem(p, "1" + a, fid, x0, 246.45, width, 1000, "gray", crop, 510, stem)
            photos.tem(p, "1" + b, fid, x0, 320.05, width, 1000, "overlay", crop, 510, stem)
        p.text(341.1, 278.5, "MitoNet", 6.1, True, TEAL, "middle")
        p.text(341.1, 286.7, "4× + 2×", 5.9, False, TEAL, "middle")
        down(p, 341.1, 292, 326, 2.1)
    with p.group("quantitative-summary-K"):
        steps = [
            ("Multiscale segmentation", "Combine MitoNet masks at 4× and 2× downsampling."),
            ("Spatial calibration", "Use the pixel size to express lengths in micrometres."),
            ("Profile outlines and centroids", "Trace each profile and locate its centroid."),
            ("Profile and field measurements", "Measure size, shape, abundance and spacing."),
            ("Paired hierarchical models", "Model profiles or fields within rats."),
        ]
        for i, (title, detail) in enumerate(steps):
            y = 400.7 + i * 25.55
            p.text(250.55, y, str(i + 1), 7.8, True, TEAL)
            p.text(260.25, y, title, 7.6, True, TEAL, limit=174)
            p.text(261.6, y + 10.1, detail, 6.17, False, MUTED, limit=175)
            if i < 4:
                down(p, 342.5, y + 12.4, y + 18.0, 1.35)
            else:
                p.text(
                    261.6,
                    y + 18.4,
                    "Pair muscles and compartments by rat.",
                    6.17,
                    False,
                    MUTED,
                    limit=174,
                )
    p.xml.append(
        '<g id="revised-mask-caption"><rect x="64" y="430.45591" width="160" height="8.1" fill="white"/>'
        '<text x="65.85" y="436.72591" font-size="6.35" fill="#363f46">'
        "Inverse Otsu thresholding, closing and opening</text></g>"
    )
    return hashlib.sha256(left.tobytes()).hexdigest()


class _MontageGrid:
    """Keep the original montage's SVG precision in both printed and editable artwork."""

    def __init__(self, page):
        self.group = page.group
        self.image = page.image
        self.n = page.n
        self.page = page

    def line(self, x1, y1, x2, y2, *args):
        self.page.line(*(round(value, 3) for value in (x1, y1, x2, y2)), *args)

    def text(self, x, y, *args):
        self.page.text(round(x, 4), round(y, 4), *args)


def montage(p, photos):
    p = _MontageGrid(p)
    # Fixed publication crop coordinates in original field pixels.
    crops = [
        (119, 2076, 1840, "1"),
        (323, 2076, 2300, "0323"),
        (89, 390, 1180, "3"),
        (291, 732, 2560, "0291"),
        (27, 75, 2310, "1"),
        (235, 2076, 675, "0235"),
        (7, 1470, 1745, "3"),
        (223, 820, 510, "0223"),
    ]
    tw = (COL - 4) / 2
    for x, label in zip(X, ["Subsarcolemmal (SS)", "Intermyofibrillar (IMF)"]):
        p.text(x + COL / 2, 10.5, label, 9.1, True, INK, "middle")
        p.line(x, 14.2, x + COL, 14.2, "#687e8b", 0.55)
    for i, (fid, a, b, suffix) in enumerate(crops):
        muscle, gt, reg = photos.fields.loc[fid, ["muscle", "genotype", "compartment"]]
        assert (muscle, gt, reg) == (
            ("EOM", "TA")[i // 4],
            ("WT", "DMD")[i % 2],
            ("SS", "IMF")[i % 4 // 2],
        )
        x = X[i % 4 // 2] + (tw + 4) * (i % 2)
        y = 28.0 + 95 * (i // 4)
        letter = "ABCDEFGH"[i]
        with p.group(f"micrograph-2{letter}"):
            p.text(x, y - 3.5, letter, 8.5, True)
            p.text(x + 11.5, y - 3.5, f"{muscle} {gt}", 7.15, True)
            for j, color in enumerate(COLORS[gt, muscle]):
                p.line(x + tw - 15 + j * 5, y - 6.2, x + tw - 10 + j * 5, y - 6.2, color, 5.6)
            photos.tem(
                p,
                "2" + letter,
                fid,
                x,
                y,
                tw,
                400,
                "overlay",
                (a, b, 2020, 1470),
                525,
                f"{gt}_{muscle}_{reg}_{suffix}",
            )
    p.text(
        6,
        214,
        "Overlay colours distinguish neighbouring mitochondrial profiles.",
        6.3,
        False,
        MUTED,
    )
    p.text(W - 6, 214, "Scale bars, 400 nm", 6.4, True, MUTED, "end")
    p.line(6, 218.8, W - 6, 218.8, "#a9b9c2", 0.45)
