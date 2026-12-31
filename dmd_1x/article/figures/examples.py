"""Draw measured examples on the original TEM crops and recompute their geometry."""

import base64
import hashlib
import io
import json
import math

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib.utils import ImageReader
from scipy.spatial import distance_matrix
from skimage.measure import regionprops

from dmd_1x.visualizations.manuscript.vector import INK, MUTED, W

spec = {
    2: (((323, 14), (52, 1)),),
    3: (((383, 8), (83, 15)), ((133, 58), (418, 14)), ((159, 28), (147, 21))),
    4: (((457, 0), (244, 0)), ((254, 2), (186, 9)), ((214, 13), (414, 9))),
}
ys = 0.975
ph = 54.0
cx = 6 + ph / 2
mx = 85.0
last = 108.0
gap = 11
panelw = (W - 6 - last - 2 * gap) / 2
line = "#a0b0bd"
mark = "#00665F"

vertical_offset = -3.0


def pixel_source(study, fid):
    base = study / "Processed"
    key = f"{fid:04d}"
    masks = base / "fields" / key
    raw = base / "filtered" / key
    meta = json.loads((masks / "input.json").read_text())
    assert meta == json.loads((raw / "input.json").read_text()) and int(meta["id"]) == fid
    gray = cv2.imread(str(raw / "native.tif"), -1)
    labels = cv2.imread(str(masks / "labels_4-2.tif"), -1)
    assert gray.shape == labels.shape == (4096, 4096) and gray.dtype == np.uint8
    return gray, labels, meta


def draw_examples(p, study, measurements, records):
    """Check all plotted examples against primary measurements and final label IDs."""
    n = p.n
    c = p.canvas
    df = (
        pd.read_csv(measurements / "measurements_cleaned.csv")
        .query("view=='primary'")
        .set_index(["field_id", "Id"])
    )
    assert len(df) == 11033 and df.index.is_unique
    fields = pd.read_csv(measurements / "fields.csv").query("view=='primary'").set_index("field_id")
    if n == 4:
        qs = pd.read_csv(measurements / "tissue_qc.csv").set_index("field_id")
    assert len(fields) == 498

    def place_tem(array, centre, angle, scale, cy, fid, idx):
        # Clip the original grayscale image in the PDF and SVG. No pixel interpolation,
        # sharpening, local contrast changes or generated content in the embedded pixels.
        X, Y = centre
        half = ph / (2 * scale)
        rad = (
            half * (abs(math.sin(angle)) + abs(math.cos(angle))) + abs(vertical_offset) / scale + 3
        )
        x0 = math.floor(X - rad)
        y0 = math.floor(Y - rad)
        x1 = math.ceil(X + rad)
        y1 = math.ceil(Y + rad)
        assert min(x0, y0) >= 0 and max(x1, y1) <= 4096
        for sign_x in (-1, 1):
            for sign_y in (-1, 1):
                u = sign_x * half
                v = sign_y * half - vertical_offset / scale
                proj_x = X + u * math.cos(angle) + v * math.sin(angle)
                proj_y = Y - u * math.sin(angle) + v * math.cos(angle)
                assert x0 + 1 < proj_x < x1 - 1 and y0 + 1 < proj_y < y1 - 1
        frame = array[y0:y1, x0:x1].copy()
        img = Image.fromarray(frame)
        iw, ih = img.width * scale, img.height * scale
        xoff = (x0 - X - 0.5) * scale
        yoff = (y0 - Y - 0.5) * scale
        px = cx - ph / 2
        py = cy - ph / 2
        deg = math.degrees(angle)
        c.saveState()
        clip = c.beginPath()
        clip.rect(px, p.h - py - ph, ph, ph)
        c.clipPath(clip, stroke=0, fill=0)
        c.translate(cx, p.h - cy - vertical_offset)
        c.rotate(-deg)
        c.drawImage(ImageReader(img), xoff, -yoff - ih, iw, ih)
        c.restoreState()
        tmp = io.BytesIO()
        img.save(tmp, "PNG")
        uri = base64.b64encode(tmp.getvalue()).decode()
        key = f"tem-{fid:04d}-{idx}"
        p.xml.extend(
            [
                f'<defs><clipPath id="window-{key}"><rect x="{px}" y="{py}" width="{ph}" height="{ph}"/></clipPath></defs>',
                f'<g id="{key}" clip-path="url(#window-{key})">',
                f'<image transform="translate({cx} {cy + vertical_offset}) rotate({deg})" x="{xoff}" y="{yoff}" width="{iw}" height="{ih}" xlink:href="data:image/png;base64,{uri}"><title>Native TEM field {fid:04d}, profile {idx}</title></image>',
                "</g>",
            ]
        )
        bar = 0.2 * pt_um
        xend = px + ph - 2.6
        y = py + ph - 3.1
        p.line(xend - bar - 0.32, y, xend + 0.32, y, "#10151a", 1.91)
        p.line(xend - bar, y, xend, y, "#ffffff", 1.22)
        return {
            "x0_px": x0,
            "y0_px": y0,
            "x1_px_exclusive": x1,
            "y1_px_exclusive": y1,
            "centre_x_px": X,
            "centre_y_px": Y,
            "rotation_deg_clockwise": round(deg, 6),
            "vertical_offset_um": vertical_offset / pt_um,
            "scale_bar_nm": 200,
            "display_width_um": ph / pt_um,
            "crop_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
        }

    pt_um = 46.0

    def width(index, cy):
        fid, idx = spec[2][0][index]
        row = df.loc[fid, idx]
        gray, mask, meta = pixel_source(study, fid)
        x, y, bw, bh = cv2.boundingRect((mask == idx).astype("uint8"))
        m = (mask[y : y + bh, x : x + bw] == idx).astype("uint8")
        (prop,) = regionprops(m)
        nm = float(meta["nm"])
        assert abs(prop.area * (nm / 1000) ** 2 - row.profile_area_um2) < 1e-8
        (contour,) = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        dy, dx = prop.centroid
        # Retain exactly the existing crop rotations for both the TEM and diagram.
        # This rotation is solely for displaying the image, never for measuring width.
        angle = np.deg2rad([14.931417465209961, 67.83365631103516][index])
        ct, st = np.cos(angle), np.sin(angle)
        rot = np.array([[ct, st], [-st, ct]])
        scale = pt_um * nm / 1000

        def relative(vertices):
            return ((vertices - [dx, dy]) @ rot) * scale

        vertices = relative(contour[:, 0, :])
        assert np.max(abs(vertices)) < ph / 2 - 3
        # Compute actual parallel supports from full native-pixel convex hull geometry.
        hull = cv2.convexHull(contour)[:, 0, :].astype(float)
        edges = np.roll(hull, -1, axis=0) - hull
        normals = np.column_stack((-edges[:, 1], edges[:, 0]))
        norms = np.linalg.norm(normals, axis=1)
        widths = np.ptp(hull @ normals.T, axis=0) / norms
        best = widths.argmin()
        unit_normal = normals[best] / norms[best] @ rot
        if unit_normal[1] < 0:
            unit_normal *= -1

        tangent = np.array([unit_normal[1], -unit_normal[0]])
        assert abs(tangent @ unit_normal) < 1e-12
        proj = vertices @ unit_normal
        distances = [proj.min(), proj.max()]
        feret = widths[best] * nm / 1000
        np.testing.assert_allclose(feret, row.feret_um, atol=1e-12, rtol=0)
        val = feret
        assert abs(np.ptp(distances) / pt_um - val) < 1e-12
        oy = cy + vertical_offset
        origin = np.array([mx, oy])
        # Shorten only the sloping supports so that they clear the adjacent micrograph and value.
        span = 21.4 if index == 1 else 12.5
        support_lines = []
        tips = []
        caption = f"{val:.2f} µm"
        with p.group(f"minimum_feret_diameter-example-{fid:04d}-{idx}"):
            info = place_tem(gray, (x + dx, y + dy), angle, scale, cy, fid, idx)
            outline = relative(cv2.approxPolyDP(contour, 0.8, True)[:, 0, :]) + origin
            p.path(outline, "#314656", 0.62, "#D5E0E7", True)
            for end, sign in zip(distances, [1, -1]):
                point = origin + unit_normal * end
                tips.append(point)
                linepoints = point + np.outer([-span, span], tangent)
                support_lines.append(linepoints.tolist())
                contact = vertices[np.isclose(proj, end, atol=1e-10, rtol=0)]
                assert len(contact) > 0 and abs(contact @ tangent).max() < span
                assert np.min(linepoints[:, 0]) > 61.5 and np.max(linepoints[:, 0]) < 109.0
                assert np.min(linepoints[:, 1]) > cy - 27 and np.max(linepoints[:, 1]) < cy + 18.0
                p.path(linepoints, mark, 0.79)
                head = point + unit_normal * sign * 3.1
                p.path([point, head - tangent * 1.42, head + tangent * 1.42], None, 0, mark, True)
            p.path([tips[0] + unit_normal, tips[1] - unit_normal], mark, 0.94)
            p.text(mx, cy + 23.6, caption, 7.3, True, INK, "middle")
        records.append(
            dict(
                figure=n,
                metric="minimum_feret_diameter",
                example="upper" if index == 0 else "lower",
                field_id=f"{fid:04d}",
                profile_id=idx,
                display_value=caption,
                metric_value=val,
                unit="µm",
                area_um2=row.profile_area_um2,
                genotype=row.genotype,
                muscle=row.muscle,
                sample=row["sample"],
                compartment=row.compartment,
                nm_per_pixel=nm,
                **info,
                method="minimum separation of parallel supporting lines",
                width_px=np.ptp(distances) / scale,
                display_support_angle_deg=np.rad2deg(np.arctan2(tangent[1], tangent[0])),
                support_lines_pt=support_lines,
                arrow_tips_pt=np.asarray(tips).tolist(),
            )
        )
        print("Width example", fid, idx, caption, val, flush=True)

    def shape(k, i, cy):
        fid, idx = spec[n][k][i]
        row = df.loc[fid, idx]
        area = row.profile_area_um2
        gray, mask, meta = pixel_source(study, fid)
        x, y, bw, bh = cv2.boundingRect((mask == idx).astype("uint8"))
        m = (mask[y : y + bh, x : x + bw] == idx).astype("uint8")
        (prop,) = regionprops(m)
        nm = float(meta["nm"])
        assert abs(prop.area * (nm / 1000) ** 2 - area) < 1e-8
        actual = [
            1 - prop.axis_minor_length / prop.axis_major_length,
            prop.solidity,
            4 * np.pi * prop.area / prop.perimeter**2,
        ]
        true = [1 - row.minor_um / row.major_um, row.solidity, row.circularity]
        assert np.allclose(actual, true, atol=0.00052)
        val = true[k]
        (contour,) = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
        dy, dx = prop.centroid
        angle = prop.orientation - np.pi / 2
        if k == 1 and idx == 14:
            angle += np.pi
        ct, st = np.cos(angle), np.sin(angle)
        R = np.array([[ct, st], [-st, ct]])
        scale = pt_um * nm / 1000

        def relative(vertices):
            return ((vertices - [dx, dy]) @ R) * scale

        vertices = relative(contour[:, 0, :])
        assert np.max(abs(vertices)) < ph / 2 - 3
        assert vertices[:, 1].max() < ph / 2 - 5
        assert np.max(abs(vertices[:, 0])) < 23.0
        group = ["elongation", "solidity", "circularity"][k]
        caption = f"{val:.3f}" if k == 1 else f"{val:.2f}"
        with p.group(f"{group}-example-{fid:04d}-{idx}"):
            assert vertices[:, 1].min() + vertical_offset > -ph / 2 + 3
            info = place_tem(gray, (x + dx, y + dy), angle, scale, cy, fid, idx)
            oy = cy + vertical_offset
            path = relative(cv2.approxPolyDP(contour, 0.8, True)[:, 0, :]) + [mx, oy]
            hull = relative(cv2.convexHull(contour)[:, 0, :]) + [mx, oy]
            if k == 1:
                p.path(hull, None, 0, "#8CD4C1", True)
            p.path(path, mark if k == 2 else "#314656", 1.05 if k == 2 else 0.62, "#D5E0E7", True)
            if k == 0:
                u = prop.axis_major_length * scale / 2
                v = prop.axis_minor_length * scale / 2
                for sign in (-1, 1):
                    p.line(mx + sign * u, oy - 1.6, mx + sign * u, oy + 1.6, mark, 0.83)
                    p.line(mx - 1.6, oy + sign * v, mx + 1.6, oy + sign * v, mark, 0.83)
                p.line(mx - u, oy, mx + u, oy, mark, 0.94)
                p.line(mx, oy - v, mx, oy + v, mark, 0.94)
            elif k == 1:
                c.saveState()
                c.setDash([2.35, 1.35])
                p.path(hull, mark, 0.94, None, True)
                c.restoreState()
                p.xml[-1] = p.xml[-1].replace("<polygon ", '<polygon stroke-dasharray="2.35 1.35" ')
            p.text(mx, cy + 20.6, caption, 7.7, True, INK, "middle")
        records.append(
            dict(
                figure=n,
                metric=group,
                example="upper" if i == 0 else "lower",
                field_id=f"{fid:04d}",
                profile_id=idx,
                display_value=caption,
                metric_value=val,
                unit="ratio",
                area_um2=area,
                genotype=row.genotype,
                muscle=row.muscle,
                sample=row["sample"],
                compartment=row.compartment,
                nm_per_pixel=nm,
                **info,
            )
        )
        print(
            group,
            fid,
            idx,
            round(val, 4),
            round(info["rotation_deg_clockwise"], 1),
            round(gray.mean(), 1),
            flush=True,
        )

    def place_header(shift):
        with p.group("compartments"):
            for x, label in (
                [(30, "TEM"), (84, "Map")] if n == 4 else [(cx, "TEM"), (mx, "Outline")]
            ):
                p.text(x, shift + 10.6, label, 8.85, True, INK, "middle")
            p.line(6, shift + 15, last, shift + 15, "#687e8b", 0.55)
            for col, name in enumerate(("Subsarcolemmal (SS)", "Intermyofibrillar (IMF)")):
                x = last + gap + (panelw + gap) * col
                p.text(x + panelw / 2, shift + 10.6, name, 9.1, True, INK, "middle", panelw - 3)
                p.line(x, shift + 15, x + panelw, shift + 15, "#687e8b", 0.55)
            if n != 2:
                for yy in [174.406, 330.311, 490.009]:
                    p.line(6, yy * ys, W - 6, yy * ys, line, 0.45)

    fibre_colour = "#A9DFD2"

    def hatch(x, y, w, h):
        p.path([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], None, 0, "#FAFBFC", True)
        for t in np.arange(1.7, w + h, 2.65):
            x1 = max(0, t - h)
            x2 = min(t, w)
            p.line(x + x1, y + t - x1, x + x2, y + t - x2, "#8593A0", 0.38)

    def density_key():
        with p.group("profile-density-key"):
            for x, label in [(11, "Fibre area"), (62, "Excluded")]:
                y = 160.15
                if x == 62:
                    hatch(x, y, 8, 6)
                p.path(
                    [(x, y), (x + 8, y), (x + 8, y + 6), (x, y + 6)],
                    "#54717A",
                    0.4,
                    fibre_colour if x == 11 else None,
                    True,
                )
                p.text(x + 10.5, y + 5.25, label, 6.45, False, INK, "start", 36)

    def fibre_shape(tissue):
        # Follow the outer pixel edges of each native 8x8 mask block. This preserves
        # the exact area at the frame edges as well as along the fibre boundary.
        block = 8
        small = tissue[::block, ::block]
        assert np.all(tissue.reshape(512, block, 512, block) == small[:, None, :, None])
        m = np.pad((small > 0).astype(np.int8), 1)
        edge = {}
        for axis in (0, 1):
            delta = np.diff(m, axis=axis)
            for y, x in zip(*np.nonzero(delta)):
                a, b = ((x - 1, y), (x, y)) if axis == 0 else ((x, y), (x, y - 1))
                if delta[y, x] < 0:
                    a, b = b, a
                assert a not in edge
                edge[a] = b
        chain = [next(iter(edge))]
        while edge:
            chain.append(edge.pop(chain[-1]))
        assert chain[-1] == chain[0]
        ring = np.array(chain[:-1], dtype=float) * block - 0.5
        ring = ring[
            np.any(np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0) != 2 * ring, axis=1)
        ]
        assert cv2.contourArea(ring.astype(np.float32)) == np.count_nonzero(tissue)
        return ring

    def cell_clip(pts, k, rect):
        # Clip the visible rectangle by the bisectors of all eligible field centroids.
        # This includes the neighbours located beyond the displayed crop.
        origin = pts[k]
        poly = rect.astype(float).copy()
        for j, q in enumerate(pts):
            if j == k:
                continue
            side = (poly - (origin + q) / 2) @ (q - origin)
            keep = side <= 0
            if not keep.any():
                return np.empty((0, 2))
            if keep.all():
                continue
            out = []
            for a, b, da, db in zip(poly, np.roll(poly, -1, axis=0), side, np.roll(side, -1)):
                if da <= 0:
                    out.append(a)
                if (da <= 0) != (db <= 0):
                    out.append(a + (b - a) * da / (da - db))
            poly = np.array(out)
        return poly

    def spatial(k, i, top):
        fid, idx = spec[n][k][i]
        gray, mask, meta = pixel_source(study, fid)
        unit = float(meta["nm"]) / 1000
        f = fields.loc[fid]
        assert (fields.component == f.component).sum() == 1 and int(f.component) == fid
        if k == 0:
            tissue_path = study / "Processed/fields" / f"{fid:04d}" / "tissue.png"
            tissue = cv2.imread(str(tissue_path), -1)
            assert tissue.shape == gray.shape and set(np.unique(tissue)) == {0, 255}
            assert 0 < np.count_nonzero(tissue) == f.owned_tissue_px == f.native_tissue_px < 4096**2
            assert qs.loc[fid]["flags"] == ("[]" if fid == 457 else "['large_exclusion']")
        else:
            assert f.owned_tissue_px == 4096**2 and f.native_tissue_px == 4096**2
            assert not qs.loc[fid].needs_review
        g = df.loc[fid].sort_index()
        pts = g[["common_x_px", "common_y_px"]].values
        ids = g.index.to_numpy()
        assert len(g) == int(f["count"]) and g.window.nunique() == 1
        if k:
            assert abs(g.voronoi_um2.sum() - f.area_um2) < 1e-8
        for id_, xy in zip(ids, pts):
            # Check that every source centroid maps to the native label without registration shifts.
            oy, ox = np.round(xy[::-1]).astype(int)
            if k == 0:
                assert tissue[oy, ox] == 255
            if mask[oy, ox] != id_:
                yy, xx = np.nonzero(mask == id_)
                assert np.allclose([xx.mean(), yy.mean()], xy, atol=0.01)
        item = ["profile_density", "nearest_neighbour_distance", "voronoi_cell_area"][k]
        um = ["profiles/µm²", "µm", "µm²"][k]
        neigh = ""
        if k == 0:
            sz = 4096
            x = y = 0
            val = float(f.density)
            area = np.count_nonzero(tissue) * unit**2
            assert abs(area - f.area_um2) < 1e-9
            assert abs(len(ids) / area - val) < 1e-12
            cap = f"{len(ids)} / {area:.2f} µm² = {val:.3f} µm⁻²"
        else:
            z = int(np.flatnonzero(ids == idx)[0])
            main = pts[z]
            if k == 1:
                d = distance_matrix(pts, pts) * unit
                np.fill_diagonal(d, np.inf)
                dst = int(d[z].argmin())
                assert d[dst].argmin() == z
                neigh = int(ids[dst])
                assert neigh == [4, 27][i]
                val = g.loc[idx].nnd_um
                assert abs(val - d[z, dst]) < 1e-10 and val <= g.loc[idx].boundary_um
                cap = f"{val:.2f} µm"
                cen = (main + pts[dst]) / 2
                sz = round(2.40 / unit)
            else:
                val = g.loc[idx].voronoi_um2
                cap = f"{val:.2f} µm²"
                cen = main
                sz = round(4.80 / unit)
            x, y = np.round(cen - (sz - 1) * 0.5).astype(int).clip(0, 4096 - sz)
        sq = 48.0
        photo = 6.0
        diagram = 60.0
        crop = gray[y : y + sz, x : x + sz]
        photoim = Image.fromarray(crop).resize((720, 720), Image.Resampling.LANCZOS)
        r = sq / sz

        def mappoint(coords):
            return (np.asarray(coords) - [x - 0.5, y - 0.5]) * r + [diagram, top]

        corners = np.array(
            [
                [x - 0.5, y - 0.5],
                [x + sz - 0.5, y - 0.5],
                [x + sz - 0.5, y + sz - 0.5],
                [x - 0.5, y + sz - 0.5],
            ]
        )
        box = mappoint(corners)
        with p.group(f"{item}-{fid:04d}-{idx}"):
            p.image(photoim, photo, top, sq, sq, f"TEM field {fid:04d}, {item.replace('_', ' ')}")
            xr = photo + sq - 2.25
            yb = top + sq - 2.6
            bar = r / unit
            p.line(xr - bar - 0.27, yb, xr + 0.27, yb, "#10151a", 1.90)
            p.line(xr - bar, yb, xr, yb, "#ffffff", 1.20)
            p.path(box, None, 0, "#F9FBFC", True)
            loc = mappoint(pts)
            if k == 0:
                with p.group(f"fibre-mask-{fid:04d}"):
                    hatch(diagram, top, sq, sq)
                    ring = fibre_shape(tissue)
                    p.path(mappoint(ring), None, 0, fibre_colour, True)
                    # Only ink the internal boundary, leaving the outer frame neutral.
                    segments = []
                    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
                        if np.any((a == b) & ((a == -0.5) | (a == sz - 0.5))):
                            continue
                        if not segments or not np.array_equal(a, segments[-1][-1]):
                            segments.append([a])
                        segments[-1].append(b)
                    for part in segments:
                        p.path(mappoint(part), "#36786E", 0.5)
                with p.group(f"profile-centroids-{fid:04d}"):
                    for X, Yc in loc:
                        p.dot(X, Yc, 1.10, "#FFFFFF")
                        p.dot(X, Yc, 0.90, "#004E4B")
            if k == 1:
                for j in [z, dst]:
                    obj = (mask[y : y + sz, x : x + sz] == ids[j]).astype(np.uint8)
                    assert np.count_nonzero(obj) == np.count_nonzero(mask == ids[j])
                    yy, xx = np.nonzero(obj)
                    assert np.allclose([xx.mean() + x, yy.mean() + y], pts[j], atol=0.01)
                    contours = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    assert len(contours) == 1
                    path = cv2.approxPolyDP(contours[0], 1.2, True)[:, 0, :] + [x, y]
                    p.path(mappoint(path), "#314656", 0.58, "#D5E0E7", True)
                a, b = loc[[z, dst]]
                p.line(*a, *b, "#ffffff", 1.8)
                p.line(*a, *b, mark, 0.97)
                for u in [a, b]:
                    p.dot(*u, 1.67, "#ffffff")
                    p.dot(*u, 1.21, mark)
            if k == 2:
                cells = [cell_clip(pts, l, corners) for l in range(len(pts))]
                site = cells[z]
                assert ((site > corners[0] + 1) & (site < corners[2] - 1)).all()
                measure = cv2.contourArea(site.astype("float32")) * unit**2
                assert abs(measure - val) < 0.0006
                # Verify the original study's discrete tissue-cell area, including rounding.
                from dmd_1x.pipeline.analysis import _voronoi

                areas = _voronoi(np.ones((4096, 4096), np.uint8), pts) * unit**2
                assert np.allclose(areas, g.voronoi_um2.values, rtol=0, atol=1e-9)
                assert (
                    abs(
                        sum(
                            cv2.contourArea(poly.astype("float32"))
                            for poly in cells
                            if len(poly) > 2
                        )
                        - sz**2
                    )
                    < 2.0
                )
                for l, poly in enumerate(cells):
                    if len(poly) > 2:
                        p.path(mappoint(poly), "#7F99AA", 0.42, None, True)
                p.path(mappoint(site), mark, 0.94, "#88D4C0", True)
                for l, (u, v) in enumerate(loc):
                    if (
                        diagram + 0.44 < u < diagram + sq - 0.44
                        and top + 0.44 < v < top + sq - 0.44
                    ):
                        p.dot(u, v, 0.85 if l != z else 1.65, "#30495D" if l != z else "#ffffff")
                        if l == z:
                            p.dot(u, v, 1.24, mark)
            p.path(box, "#849DAC", 0.48, None, True)
            p.text(57, top + 56.5, cap, 6.48 if k == 0 else 7.45, True, INK, "middle", 101)
        records.append(
            {
                "figure": n,
                "metric": item,
                "example": "upper" if i == 0 else "lower",
                "field_id": f"{fid:04d}",
                "profile_id": idx if idx else "",
                "neighbour_id": neigh,
                "display_value": cap,
                "metric_value": val,
                "unit": um,
                "field_count": len(g),
                "field_area_um2": f.area_um2,
                "genotype": f.genotype,
                "muscle": f.muscle,
                "sample": f["sample"],
                "compartment": f.compartment,
                "nm_per_pixel": unit * 1e3,
                "x0_px": x,
                "y0_px": y,
                "x1_px_exclusive": x + sz,
                "y1_px_exclusive": y + sz,
                "centre_x_px": x + (sz - 1) / 2,
                "centre_y_px": y + (sz - 1) / 2,
                "rotation_deg_clockwise": 0,
                "vertical_offset_um": 0,
                "scale_bar_nm": 1000,
                "display_width_um": sz * unit,
                "crop_sha256": hashlib.sha256(photoim.tobytes()).hexdigest(),
            }
        )
        if k == 0:
            records[-1].update(
                fibre_mask=str(tissue_path.relative_to(study)),
                fibre_area_px=np.count_nonzero(tissue),
                full_image_area_um2=tissue.size * unit**2,
                excluded_fraction=1 - np.count_nonzero(tissue) / tissue.size,
                tissue_qc_flags=qs.loc[fid]["flags"],
            )
        print(item, fid, idx, cap, flush=True)

    if n == 2:
        place_header(219.55)
        p.text(57, 248.0, "Profile width", 7.35, False, INK, "middle")
        for i in [0, 1]:
            width(i, 283.1 + 62.3 * i)
        p.line(6, 392.65, W - 6, 392.65, line, 0.45)
        p.text(
            6,
            401.3,
            "Each arrow marks the minimum distance between parallel lines enclosing the profile. Scale bars in the width examples, 200 nm.",
            6.47,
            False,
            MUTED,
            "start",
            W - 12,
        )
    elif n == 3:
        place_header(0)
        for k, form in enumerate(["1 − minor/major", "Area / hull area", "4πA / P²"]):
            yy = (30.5 + k * 155.9055) * ys
            p.text((6 + last) / 2, yy, form, 7.35, False, INK, "middle")
            for i in [0, 1]:
                shape(k, i, yy + 35.5 + 62.3 * i)
        p.text(
            6,
            486.15,
            "TEM crops and outlines share the same scale and orientation. Scale bars, 200 nm. Dashed lines mark convex hulls. A = area. P = perimeter.",
            6.40,
            False,
            MUTED,
            "start",
            W - 12,
        )
    else:
        place_header(0)
        for k, form in enumerate(
            ["Count / shaded fibre area", "Centroid to centroid", "Area closest to one centroid"]
        ):
            yy = (30.5 + k * 155.9055) * ys
            p.text(57, yy, form, 7.2 if k != 2 else 6.85, False, INK, "middle", 104)
            for i in [0, 1]:
                spatial(k, i, yy + 6.5 + 62.9 * i)
            if k == 0:
                density_key()
        p.text(
            6,
            486.15,
            "Scale bars, 1 µm. Dots mark profile centroids. The line joins nearest neighbours. The shaded polygon is the selected Voronoi cell.",
            6.45,
            False,
            MUTED,
            "start",
            W - 12,
        )
