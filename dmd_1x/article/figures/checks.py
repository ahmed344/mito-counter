"""Check PDF images, bracket labels, plotted mark coordinates and width geometry."""

import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import pypdf

from .charts import AXES, MM, PANELS, STEP, display, fig, pts


def verify_width(svg, examples):
    for item in examples:
        if item["figure"] != 2 or "profile_id" not in item:
            continue
        key = f"minimum_feret_diameter-example-{item['field_id']}-{item['profile_id']}"
        example = svg.find(f".//{{*}}g[@id='{key}']")
        left, right = pts(example[5]), pts(example[7])
        tips = np.array([pts(example[6])[0], pts(example[8])[0]])
        tangent = (left[1] - left[0]) / np.linalg.norm(left[1] - left[0])
        normal = np.array([-tangent[1], tangent[0]])
        assert abs(normal @ (right[1] - right[0])) < 0.002
        assert abs(tangent @ (tips[1] - tips[0])) < 0.002
        assert np.max(abs(np.sum((tips - np.vstack([left[0], right[0]])) * normal, axis=1))) < 0.002
        assert abs(np.linalg.norm(tips[1] - tips[0]) / 46 - item["metric_value"]) < 0.00003


def verify(combined, numbers, crops, printed, plotted, panels_only):
    output = combined.parent
    doc = pypdf.PdfReader(combined)
    assert len(doc.pages) == len(numbers)
    assert (
        len(printed) == printed.id.nunique() == 56 and (printed.groupby("panel").size() == 4).all()
    )
    assert len(plotted) == 224 and len(plotted[plotted.rat == "equal_rats"]) == 56
    assert not printed.duplicated(["metric", "compartment", "comparison", "stratum"]).any()
    assert len(crops) == (0 if panels_only else 29 if 1 in numbers else 22)
    for n, page in zip(numbers, doc.pages, strict=True):
        svg = ET.parse(output / f"Editable/Figure_{n}.svg")
        assert abs(float(page.mediabox.width) / MM - 170) < 0.001
        height = {1: 195, 2: 72 if panels_only else 155, 3: 185, 4: 185}[n]
        assert abs(float(page.mediabox.height) / MM - height) < 0.001
        images = sorted(hashlib.sha256(im.image.tobytes()).hexdigest() for im in page.images)
        assert images == sorted(r["crop_sha256"] for r in crops if r["figure"] == n)
        assert len(svg.findall(".//{*}image")) == len(images)
        if n == 1:
            continue
        if n == 2 and not panels_only:
            verify_width(svg, crops)
        text = page.extract_text()
        for rec in printed[printed.panel.str.startswith(str(n))].itertuples():
            group = svg.find(f'.//{{*}}g[@id="{rec.id}"]')
            assert group[0].text == rec.label and rec.label in text, rec.label
            assert group[0].get("fill") == fig.COLOR[rec.symbol]
            assert len(group.findall("{*}polyline")) == 2
        for rec in plotted[plotted.panel.str.startswith(str(n))].itertuples():
            prefix = f"{rec.panel}-{rec.genotype}-{rec.muscle}"
            index = PANELS[n].index(rec.metric)
            low, high = display(rec.metric, AXES[rec.metric][:2])

            def y(value, rec=rec, low=low, high=high, n=n, index=index):
                scaled = (display(rec.metric, value) - low) / (high - low)
                baseline = 224 if n == 2 and not panels_only else 23.5 + index * STEP
                orig = baseline + 123.4 - scaled * 77.8
                if panels_only:
                    return orig
                return orig + 17 if n == 2 else 0.975 * orig

            if rec.rat == "equal_rats":
                group = svg.find(f".//{{*}}g[@id='{prefix}-estimate']")
                assert len(group) == 8
                assert abs(float(group[-1].get("cy")) - y(rec.value)) < 0.00011
                np.testing.assert_allclose(
                    pts(group[3])[:, 1], [y(rec.lo), y(rec.hi)], rtol=0, atol=0.0011
                )
            else:
                group = svg.find(f".//{{*}}g[@id='{prefix}-rats']")
                assert len(group) == 3
                assert abs(pts(group[int(rec.rat[-1]) - 1])[:, 1].mean() - y(rec.value)) < 0.0011
    summary = {
        "figures": numbers,
        "checked_brackets": len(printed),
        "checked_rat_summaries": int(sum(plotted.rat != "equal_rats")),
        "checked_estimates": int(sum(plotted.rat == "equal_rats")),
        "checked_embedded_images": len(crops),
        "panels": printed.panel.nunique(),
        "file": combined.name,
        "sha256": hashlib.sha256(combined.read_bytes()).hexdigest(),
    }
    (output / "Sources" / "Verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
