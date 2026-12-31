"""Observed distributions, equal-rat estimates and S1/S2 contrasts for Figures 2–4."""

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from reportlab.pdfbase import pdfmetrics

from dmd_1x.visualizations.manuscript import graphs as fig
from dmd_1x.visualizations.manuscript.vector import INK, MM, MUTED, Page, W

ORDER = [("WT", "EOM"), ("DMD", "EOM"), ("DMD", "TA"), ("WT", "TA")]
COL = (W - 26) / 2
X = (6, W - 6 - COL)
WIDTH, ELONG, SOLID, CIRC, DENS, NND, VOR = METRICS = (
    "Minimum_Feret_Diameter",
    "Elongation",
    "Solidity",
    "Circularity",
    "Profile_density",
    "NND",
    "Voronoi_Cell_Area",
)
PANELS = {2: [WIDTH], 3: [ELONG, SOLID, CIRC], 4: [DENS, NND, VOR]}
NAMES = {
    WIDTH: "Minimum Feret diameter (µm)",
    ELONG: "Normalised elongation",
    SOLID: "Solidity (S)",
    CIRC: "Circularity",
    DENS: "Profile density (profiles/µm²)",
    NND: "Nearest-neighbour distance (µm)",
    VOR: "Voronoi cell area (µm²)",
}
TITLES = {
    1: "IMF and SS fields and the quantitative workflow",
    2: "Representative fields and mitochondrial width",
    3: "Mitochondrial profile shape",
    4: "Mitochondrial profile density and spatial organisation",
}
COLS = ["genotype", "muscle", "compartment"]
CELL = ["metric", *COLS]
RAT = [*CELL, "rat"]
AXES = {
    WIDTH: (0, 2.2, [0, 0.5, 1, 1.5, 2]),
    ELONG: (0, 1, [0, 0.25, 0.5, 0.75, 1]),
    SOLID: (0.1, 1, [0.1, 0.5, 0.8, 0.95, 1]),
    CIRC: (0, 0.8, [0, 0.2, 0.4, 0.6, 0.8]),
    DENS: (0, 1.1, [0, 0.25, 0.5, 0.75, 1]),
    NND: (0, 3.3, [0, 1, 2, 3]),
    VOR: (0.01, 100, [0.01, 0.1, 1, 10, 100]),
}
COLORS = fig.PALETTE
TICK = "#415365"
RULE = "#a0b0bd"
GRID = "#c9d4df"
STEP = 55 * MM


def read_raw(measurements):
    """Use native measurements at full precision including the zero-count field."""

    def frame(name):
        df = pd.read_csv(measurements / name, float_precision="round_trip")
        df = df.loc[df["view"] == "primary"].copy()
        assert df.rat.eq(df.genotype + "_" + df["sample"]).all()
        return df

    profiles, fields = frame("measurements_cleaned.csv"), frame("fields.csv")
    assert len(fields) == 498 and fields.field_id.is_unique
    assert len(profiles) == 11033 and not profiles.duplicated(["field_id", "Id"]).any()
    assert fields.loc[fields["count"] == 0, "field_id"].tolist() == [66]
    np.testing.assert_array_equal(
        fields["count"], fields.field_id.map(profiles.groupby("field_id").size()).fillna(0)
    )
    np.testing.assert_allclose(fields.density, fields["count"] / fields.area_um2)
    assert profiles.minor_um.gt(0).all() and profiles.major_um.ge(profiles.minor_um).all()
    profiles[ELONG] = 1 - profiles.minor_um / profiles.major_um
    assert profiles[ELONG].between(0, 1).all()
    profiles = profiles.rename(
        columns={
            "feret_um": WIDTH,
            "solidity": SOLID,
            "circularity": CIRC,
            "nnd_um": NND,
            "voronoi_um2": VOR,
        }
    )
    keys = [*COLS, "rat", "field_id"]
    fields["Id"] = pd.NA
    parts = []
    for metric in METRICS:
        x = fields.rename(columns={"density": DENS}) if metric == DENS else profiles
        selected = (
            x[[*keys, "Id", metric]]
            .dropna(subset=[metric])
            .rename(columns={metric: "value"})
            .copy()
        )
        selected["metric"] = metric
        selected["Id"] = selected["Id"].astype("Int64")
        assert len(selected) == {DENS: 498, NND: 8180}.get(metric, 11033)
        parts.append(selected)
    data = pd.concat(parts, ignore_index=True)
    assert len(data) == 63843 and data.groupby(RAT).ngroups == 168
    obs = []
    for k, sub in data.groupby(RAT):
        g = sub.groupby("field_id").value.agg(["median", "size"]).sort_values("median")
        if k[0] == DENS:
            f = fields.set_index("field_id").loc[g.index]
            value = f["count"].sum() / f.area_um2.sum()
        else:
            index = np.searchsorted(g["size"].cumsum(), g["size"].sum() / 2, side="left")
            value = g["median"].iat[index]
        obs.append([*k, value, len(sub), len(g)])
    return data, pd.DataFrame(obs, columns=[*RAT, "observed", "n", "fields"])


def display(metric, value):
    value = np.asarray(value)
    if metric == SOLID:
        return 1 - np.sqrt(1 - value)
    return np.log10(value) if metric == VOR else value


def violin(p, raw, muscle_key, center, fy):
    vals = raw.value.to_numpy()
    a, b = display(raw.metric.iat[0], [vals.min(), vals.max()])
    grid = np.linspace(a, b, 256)
    matrix = []
    for i in [1, 2, 3]:
        v = vals[raw.rat.eq(muscle_key[0] + "_S" + str(i))]
        d = fig.util.estimate_density(display(raw.metric.iat[0], v), grid)
        matrix.append(d * len(v))
    matrix = np.vstack(matrix)
    assert np.isfinite(matrix).all() and matrix.sum(axis=0).max() > 0
    matrix *= 37.5 / matrix.sum(axis=0).max()
    left = center - matrix.sum(axis=0) / 2
    edges = [left] + list(left + matrix.cumsum(axis=0))
    y = fy(grid)
    for i, fill in enumerate(COLORS[muscle_key]):
        p.path([*zip(edges[i], y), *zip(edges[i + 1][::-1], y[::-1])], None, fill=fill, closed=True)
    for i, x in enumerate(edges):
        p.path(zip(x, y), INK, 0.22 if i in (0, 3) else 0.15)
    for i in (0, -1):
        p.line(edges[0][i], y[i], edges[-1][i], y[i], INK, 0.20)
    return lambda v: np.interp(v, y[::-1], matrix.sum(axis=0)[::-1] * 0.5)


def overlay_positions(half_width, heights):
    """Match the thin plate, constraining each mark to the local silhouette."""
    r1, r2, r3, _lo, mid, _hi = heights
    centers = np.array([r1, r2, mid, r3])
    # Each rat and the summary use different x positions even if their y coordinates agree.
    limits = half_width(centers) - 2.27
    assert min(limits) > 0
    prefer = np.array([-7.8, -2.6, 2.6, 7.8])
    dist = 4.88
    maxpos = limits.copy()
    for i in [3, 2, 1]:
        maxpos[i - 1] = min(maxpos[i - 1], maxpos[i] - dist)
    x = np.minimum(maxpos, np.maximum(-limits, prefer))
    for i in [1, 2, 3]:
        x[i] = max(x[i], x[i - 1] + dist)
    assert np.all(np.abs(x) <= limits + 1e-8), (limits, x, heights)
    assert np.min(np.diff(x)) >= dist - 0.001
    return x[[0, 1, 3, 2]]


def diamond(p, x, y, fill):
    r = 1.88
    p.path([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], "#0a1119", 0.44, fill, True)


def interval(p, x, y, lo, hi):
    assert hi < y < lo
    # True y positions. Draw under the opaque dot, so the median stays round.
    for color, lw in [("#ffffff", 1.22), ("#070b0d", 0.72)]:
        p.line(x, lo, x, hi, color, lw)
        for end in [lo, hi]:
            # If a cap lies behind the dot, confine its width to the stem.
            # This prevents little square corners protruding from the halo.
            hw = 1.6 if abs(end - y) >= 1.82 else lw / 2
            p.line(x - hw, end, x + hw, end, color, lw)
    p.dot(x, y, 1.85, "#ffffff")
    p.dot(x, y, 1.46, "#06080a")


def read_estimates(tables):
    raw = pd.read_csv(tables / "Violin_estimates.csv", float_precision="round_trip")
    assert len(raw) == 56
    raw = raw.rename(
        columns={
            "Panel": "panel",
            "Genotype": "genotype",
            "Muscle": "muscle",
            "Compartment": "compartment",
            "95% HDI lower": "lo",
            "95% HDI upper": "hi",
            "Posterior median": "estimate",
        }
    )
    raw = raw.set_index(["panel", *COLS])
    assert raw.index.is_unique and np.isfinite(raw[["lo", "estimate", "hi"]]).all().all()
    assert ((raw.lo < raw.estimate) & (raw.estimate < raw.hi)).all()
    return raw


class Labels:
    def __init__(self, tables):
        a = pd.read_csv(tables / "Supplementary_values.csv", float_precision="round_trip")
        keys = ["metric", "contrast", "stratum"]
        self.src = a[a.figure.isin(["S1", "S2"])].set_index(keys)
        assert len(a) == 133 and len(self.src) == 56 and self.src.index.is_unique
        self.printed = []

    def add(self, p, panel, metric, region, centers, y, a, b):
        g1, m1 = ORDER[a]
        g2, m2 = ORDER[b]
        if g1 == g2:
            assert m1 == "EOM" and m2 == "TA"
            tag = "muscle"
            group = g1
            direction = "TA − EOM"
        else:
            assert m1 == m2 and {g1, g2} == {"WT", "DMD"}
            tag = "genotype"
            group = m1
            direction = "DMD − WT"
        r = self.src.loc[(metric, tag, group + " · " + region)]
        assert r.figure == ("S1" if tag == "genotype" else "S2")
        med, lo, hi, pdirection = r["median"], r.hdi_low, r.hdi_high, r.probability_of_direction
        assert lo < med < hi and 0.5 <= pdirection <= 1
        sym = "*" if lo > 0 or hi < 0 else "†" if pdirection >= 0.9 else "ns"
        assert sym == r.marker
        digits = 4 if metric == SOLID else 3
        while med != 0 and round(med, digits) == 0:
            digits += 1
        label = f"{med:+.{digits}f} {sym}".replace("-", "−")
        assert label.split()[0] == r.display.split()[0]
        col = fig.COLOR[sym]
        x1, x2 = centers[a], centers[b]
        mid = (x1 + x2) / 2
        # The smallest effect on the solidity scale needs a fifth decimal.
        w = pdfmetrics.stringWidth(label, "DejaVuSans-Bold", 1)
        size = min(6.55, (x2 - x1 - 8.55) / w)
        assert size > 5.85, (label, size)
        gid = f"contrast-{panel}-{a + 1}-{b + 1}"
        with p.group(gid):
            width = p.text(mid, y + 0.347 * size, label, size, True, col, "middle")
            for x, sg in [(x1, -1), (x2, 1)]:
                end = mid + sg * (width / 2 + 1.07)
                assert abs(x - end) > 3.15
                p.path([(x, y + 2.14), (x, y), (end, y)], col, 0.61)
        self.printed.append(
            {
                "panel": panel,
                "id": gid,
                "metric": metric,
                "compartment": region,
                "comparison": tag,
                "stratum": group,
                "sign_convention": direction,
                "left": m1 + " " + g1,
                "right": m2 + " " + g2,
                "estimate": med,
                "lo": lo,
                "hi": hi,
                "pd": pdirection,
                "symbol": sym,
                "label": label,
                "source": r.figure,
            }
        )


class Plot(Page):
    """Render a panel on the original drawing grid before fitting it to the example column."""

    def panel(self, x, y, panel, metric, comp, data, animals, cells, record, labels):
        left, right = x + 20, x + COL - 1.6
        gap = (right - left) / 4
        centers = [left + (i + 0.5) * gap for i in range(4)]
        self.text(x, y + 7, panel[1], 8.95, True)
        self.text(x + 11.6, y + 7, NAMES[metric], 7.9, True)
        title = {
            DENS: "Fields",
            SOLID: "Profiles · 1 − √(1 − S) scale",
            VOR: "Profiles · log scale",
        }.get(metric, "Profiles")
        self.text(right, y + 7, title, 6.55, False, MUTED, "end")
        for a, b, off in [(0, 3, 16.9), (1, 2, 27.2), (0, 1, 37.5), (2, 3, 37.5)]:
            labels.add(self, panel, metric, comp, centers, y + off, a, b)
        top, bottom = y + 45.6, y + 123.4
        low, high, ticks = AXES[metric]
        low, high = display(metric, [low, high])

        def fy(value):
            coord = bottom - (np.asarray(value) - low) / (high - low) * (bottom - top)
            assert np.min(coord) >= top - 1e-6 and np.max(coord) <= bottom + 1e-6
            return coord

        def z(value):
            return float(fy(display(metric, value)))

        for v in ticks:
            ty = z(v)
            self.line(left - 1.5, ty, right, ty, "#ced9e1", 0.36)
            self.text(left - 3, ty + 2.12, f"{v:g}", 6.35, False, TICK, "end")
        self.path([(left, top), (left, bottom), (right, bottom)], "#40515d", 0.48)
        for pos, (gt, mu) in enumerate(ORDER):
            key = (metric, gt, mu, comp)
            raw = data.get_group(key)
            cen = centers[pos]
            with self.group(f"{panel}-{gt}-{mu}-observations"):
                hw = violin(self, raw, (gt, mu), cen, fy)
            cell = cells.loc[panel, gt, mu, comp]
            xx = overlay_positions(
                hw,
                [z(animals.loc[(*key, gt + "_S" + str(i))].observed) for i in (1, 2, 3)]
                + [z(cell.lo), z(cell.estimate), z(cell.hi)],
            )
            with self.group(f"{panel}-{gt}-{mu}-rats"):
                for i, color in enumerate(COLORS[gt, mu]):
                    rat = gt + "_S" + str(i + 1)
                    value = animals.loc[(*key, rat)].observed
                    diamond(self, cen + xx[i], z(value), color)
                    record.append([panel, *key, rat, value, None, None])
            with self.group(f"{panel}-{gt}-{mu}-estimate"):
                interval(self, cen + xx[3], z(cell.estimate), z(cell.lo), z(cell.hi))
                record.append([panel, *key, "equal_rats", cell.estimate, cell.lo, cell.hi])
            self.text(cen, bottom + 9.1, gt, 6.95, False, INK, "middle")
        for index, mu in enumerate(["EOM", "TA"]):
            cx = (centers[index * 2] + centers[index * 2 + 1]) / 2
            tw = self.text(cx, bottom + 19.2, mu, 7.22, True, INK, "middle") / 2
            for sign in (-1, 1):
                self.line(
                    cx + sign * (tw + 3.1),
                    bottom + 16.7,
                    cx + sign * 0.82 * gap,
                    bottom + 16.7,
                    RULE,
                    0.48,
                )


def quant_panels(n, output, grouped, animals, cells, record, labels):
    plot = Plot(n, output, TITLES[n], basename="_scratch")
    plot.xml = []
    for row, metric in enumerate(PANELS[n]):
        y = (224 if n == 2 else 23.5) + STEP * row
        for col, (x, comp) in enumerate(zip(X, ("SS", "IMF"))):
            panel = str(n) + ("IJ" if n == 2 else "ABCDEF")[2 * row + col]
            with plot.group(f"panel-{panel}"):
                plot.panel(x, y, panel, metric, comp, grouped, animals, cells, record, labels)
    return ET.fromstring("<panels>" + "\n".join(plot.xml) + "</panels>")


def plot_without_examples(p, grouped, animals, cells, record, labels):
    """Render the full-width chart grid without the illustrative column."""
    n = p.n
    if n == 2:
        p.h = 72 * MM
        p.canvas.setPageSize((W, p.h))
        p.xml[1] = p.xml[1].replace("185mm", "72mm").replace(f"{185 * MM:.5f}", f"{p.h:.5f}")
    for x, label in zip(X, ("Subsarcolemmal (SS)", "Intermyofibrillar (IMF)")):
        p.text(x + COL / 2, 10.6, label, 9.1, True, INK, "middle")
        p.line(x, 15, x + COL, 15, "#687e8b", 0.55)
    for row, metric in enumerate(PANELS[n]):
        y = 23.5 + STEP * row
        for col, (x, comp) in enumerate(zip(X, ("SS", "IMF"))):
            panel = str(n) + ("IJ" if n == 2 else "ABCDEF")[2 * row + col]
            with p.group(f"panel-{panel}"):
                Plot.panel(p, x, y, panel, metric, comp, grouped, animals, cells, record, labels)
    draw_key(p)


def pts(a):
    return np.array([list(map(float, z.split(","))) for z in a.attrib["points"].split()])


def draw_key(q):
    with q.group("key"):
        y = q.h - 34.4
        q.line(6, y, W - 6, y, RULE, 0.48)
        for i, fill in enumerate(["#415365", "#91a3b2", "#ebf1f5"]):
            diamond(q, 9 + 22 * i, y + 7.6, fill)
            q.text(13.3 + 22 * i, y + 10, "S" + str(i + 1), 6.55, True)
        q.text(76, y + 10, "Observed rat summaries", 6.5, False, INK)
        interval(q, 176, y + 7.6, y + 11.45, y + 3.75)
        q.text(
            182.5,
            y + 10,
            "Posterior median and 95% HDI (equal rat weights)",
            6.5,
            False,
            INK,
            limit=W - 190,
        )
        q.text(
            6,
            y + 20.4,
            "Brackets show DMD − WT within each muscle and TA − EOM within each genotype. Each genotype includes three rats.",
            6.55,
            False,
            INK,
            limit=W - 12,
        )
        for s, x, align, label in [
            ("*", 6, "start", "95% HDI excludes zero"),
            ("†", W / 2 - 5, "middle", "HDI includes zero, pd ≥ 90%"),
            ("ns", W - 6, "end", "HDI includes zero, pd < 90%"),
        ]:
            q.text(x, y + 30.7, s + "  " + label, 6.6, True, fig.COLOR[s], align)


def key(n, p):
    # Respect the precision of the original shared key when repositioning it.
    q = Page(n, p.pdf.parent.parent, TITLES[n], basename="_scratch")
    q.xml = []
    if n == 2:
        q.h = 145 * MM
    draw_key(q)

    return ET.fromstring("\n".join(q.xml))


def compose(p, panels):
    """Fit the chart geometry to the publication layout without changing the displayed scale."""
    n = p.n
    last = 108.0
    gap = 11
    panelw = (W - 6 - last - 2 * gap) / 2

    def Y(y):
        return y + 17 if n == 2 else y * 0.975

    def lineart(a, coords):
        def transform(col):
            return None if col in (None, "none") else col

        p.path(
            coords,
            transform(a.get("stroke")),
            float(a.get("stroke-width", 0)),
            transform(a.get("fill")),
            a.tag == "polygon",
        )

    def text(a, x, y, sz=None):
        return p.text(
            x,
            y,
            a.text,
            sz or float(a.get("font-size")),
            a.get("font-weight") == "700",
            a.get("fill"),
            a.get("text-anchor"),
        )

    def plain(a):
        if a.tag == "text":
            text(a, float(a.get("x")), float(a.get("y")))
        elif a.tag == "circle":
            p.dot(float(a.get("cx")), float(a.get("cy")), float(a.get("r")), a.get("fill"))
        else:
            lineart(a, pts(a))

    with p.group("key"):
        for a in key(n, p):
            if n == 2:
                for attr in ("y", "cy"):
                    if attr in a.attrib:
                        a.set(attr, str(float(a.get(attr)) + 10 * MM))
                if "points" in a.attrib:
                    a.set("points", " ".join(f"{u},{v + 10 * MM}" for u, v in pts(a)))
            plain(a)

    for group in panels:
        if not group.get("id").startswith("panel-"):
            continue
        letter = group.get("id")[-1]
        col = "ABCDEFGHIJ".index(letter) % 2
        X = last + gap + (panelw + gap) * col
        right = X + panelw - 1.6
        base = float(group[0].get("x"))
        oldaxis = base + 20
        oldwidth = 206.3449
        axis = X + 17.25
        scale = (right - axis) / oldwidth

        def map_x(x, axis=axis, oldaxis=oldaxis, scale=scale):
            return axis + (x - oldaxis) * scale

        def mappts(a, map_x=map_x):
            pi = pts(a)
            pi[:, 0] = map_x(pi[:, 0])
            pi[:, 1] = Y(pi[:, 1])
            return pi

        with p.group(group.get("id")):
            for ii, a in enumerate(group):
                if a.tag == "text":
                    xx = float(a.get("x"))
                    if ii < 3:
                        xx = [X, X + 11, right][ii]
                    elif a.get("text-anchor") == "end":
                        xx = axis - 3
                    else:
                        xx = map_x(xx)
                    sz = None
                    if ii == 1 and (n == 2 or n == 4):
                        free = (
                            right
                            - (X + 11)
                            - pdfmetrics.stringWidth(
                                group[2].text, "DejaVuSans", float(group[2].get("font-size"))
                            )
                            - 6.1
                        )
                        sz = min(7.9, free / pdfmetrics.stringWidth(a.text, "DejaVuSans-Bold", 1))
                        sz = round(sz, 3)
                    text(a, xx, Y(float(a.get("y"))), sz)
                elif a.tag == "polyline":
                    pi = mappts(a)
                    if a.get("stroke") == "#a0b0bd":
                        # Preserve the whitespace at both edges of muscle names.
                        pi[0, 0] += -2.2 if pi[1, 0] < pi[0, 0] else 2.2
                    lineart(a, pi)
                else:
                    assert a.tag == "g"
                    id = a.get("id")
                    with p.group(id):
                        if id.startswith("contrast-"):
                            label = a[0]
                            cx0 = map_x(float(label.get("x")))
                            size = 6.15
                            y = Y(float(label.get("y")))
                            tw = text(label, cx0, y, size)

                            for poly, sign in zip(a[1:], [-1, 1]):
                                pi = mappts(poly)
                                pi[-1, 0] = cx0 + sign * (tw / 2 + 1.15)
                                if sign * (pi[0, 0] - pi[-1, 0]) < 1.6:
                                    pi[0:2, 0] = pi[-1, 0] + sign * 1.6
                                assert sign * (pi[0, 0] - pi[-1, 0]) > 1.59
                                lineart(poly, pi)
                        elif id.endswith("-observations"):
                            for a1 in a:
                                lineart(a1, mappts(a1))
                        elif id.endswith("-rats"):
                            for a1 in a:
                                origpts = pts(a1)
                                center = np.mean(origpts, axis=0)
                                newpts = (origpts - center) * 0.91 + [map_x(center[0]), Y(center[1])]
                                lineart(a1, newpts)
                        elif id.endswith("-estimate"):
                            for a1 in a:
                                if a1.tag == "circle":
                                    p.dot(
                                        map_x(float(a1.get("cx"))),
                                        Y(float(a1.get("cy"))),
                                        float(a1.get("r")) * 0.92,
                                        a1.get("fill"),
                                    )
                                else:
                                    lineart(a1, mappts(a1))
                        else:
                            raise ValueError(id)
