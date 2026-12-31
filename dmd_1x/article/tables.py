"""Rebuild both manuscript CSVs from paired, response-scale posterior draws.

Uses the study's equal-rat aggregation, contrast vectors and shortest empirical
interval convention. Keep the chain/draw axes aligned until after differencing.
"""

import csv
import hashlib
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Outcome(NamedTuple):
    name: str
    unit: str
    panels: tuple[str, str]


OUTCOMES = {
    "Minimum_Feret_Diameter": Outcome("Profile width", "µm", ("2I", "2J")),
    "Elongation": Outcome("Normalised elongation", "", ("3A", "3B")),
    "Solidity": Outcome("Solidity", "", ("3C", "3D")),
    "Circularity": Outcome("Circularity", "", ("3E", "3F")),
    "Profile_density": Outcome("Profile density", "profiles/µm²", ("4A", "4B")),
    "NND": Outcome("Nearest-neighbour distance", "µm", ("4C", "4D")),
    "Voronoi_Cell_Area": Outcome("Voronoi cell area", "µm²", ("4E", "4F")),
}
WIDTH = "Minimum_Feret_Diameter"
GENOTYPES = ("WT", "DMD")
MUSCLES = ("EOM", "TA")
REGIONS = ("SS", "IMF")
RATS = [f"{g}_S{i}" for g in GENOTYPES for i in range(1, 4)]
CONDITIONS = [(m, c) for m in MUSCLES for c in REGIONS]
# File digests identify the corrected release, including labels, precision and order.
PUBLISHED = {
    "Violin_estimates.csv": "56a78d1de3629256917a96eddf0de8d36c4bd1de4d6fe30eff5306291b2060fe",
    "Supplementary_values.csv": "c0ec8360fb3ac4ccc5a8c6c4a73cedb83c2c44afc8106712d22707374005f1fc",
}


def contrast_plan():
    """Columns index WT then DMD, within each EOM SS, EOM IMF, TA SS, TA IMF."""
    eye = np.eye(8).reshape(2, 2, 2, 8)
    for m, muscle in enumerate(MUSCLES):
        for c, region in enumerate(REGIONS):
            yield "S1", "genotype", f"{muscle} · {region}", eye[1, m, c] - eye[0, m, c]
    for g, genotype in enumerate(GENOTYPES):
        for c, region in enumerate(REGIONS):
            yield "S2", "muscle", f"{genotype} · {region}", eye[g, 1, c] - eye[g, 0, c]
    gap = eye[:, :, 1] - eye[:, :, 0]
    for m, muscle in enumerate(MUSCLES):
        for g, genotype in enumerate(GENOTYPES):
            yield "S3", "compartment", f"{muscle} · {genotype}", gap[g, m]
    for m, muscle in enumerate(MUSCLES):
        yield "S4", "genotype_compartment", muscle, gap[1, m] - gap[0, m]
    yield "S4", "three_way", "TA − EOM", gap[1, 1] - gap[0, 1] - gap[1, 0] + gap[0, 0]
    for c, region in enumerate(REGIONS):
        yield (
            "S5",
            "genotype_muscle",
            region,
            eye[1, 1, c] - eye[1, 0, c] - eye[0, 1, c] + eye[0, 0, c],
        )
    for g, genotype in enumerate(GENOTYPES):
        yield "S5", "muscle_compartment", genotype, gap[g, 1] - gap[g, 0]


def load_groups(path: Path, metric: str):
    """Read full rat draws or a compact archive containing the eight sample cells."""
    with np.load(path, allow_pickle=False) as data:
        if (
            metric == WIDTH
            and "chain_file" in data
            and data["chain_file"].item() == "w_gmix_-1_0.npz"
        ):
            raise ValueError(
                f"{path}: earlier width fit. Supply the corrected draw file with --width"
            )
        for field, expected in (("condition", CONDITIONS), ("rat_names", RATS)):
            if field in data and not np.array_equal(data[field], expected):
                raise ValueError(f"{path}: unexpected {field} order")
        if "rats" in data:
            rats = data["rats"]
            if rats.ndim != 4 or rats.shape[2:] != (6, 4):
                raise ValueError(f"{path}: expected six rats with four conditions")
            samples = (
                rats.reshape(*rats.shape[:2], 2, 3, 4)
                .mean(axis=-2)
                .reshape(*rats.shape[:2], 8)
            )
            if "sample" in data and not np.array_equal(data["sample"], samples):
                raise ValueError(f"{path}: saved cells disagree with equal-rat means")
        elif "sample" in data:
            samples = data["sample"]
        else:
            raise ValueError(f"{path}: no rat or sample draws")
    if (
        samples.ndim != 3
        or samples.shape[0] != 4
        or samples.shape[1] < 2
        or samples.shape[2] != 8
        or not np.isfinite(samples).all()
    ):
        raise ValueError(
            f"{path}: expected finite values for four chains × draws × eight cells"
        )
    return samples


def summarize(x):
    """Columnwise posterior median and shortest contiguous empirical 95% HDI."""
    ordered = np.sort(x.reshape(-1, x.shape[-1]), axis=0)
    k = int(len(ordered) * 0.95)
    i = np.argmin(ordered[k:] - ordered[:-k], axis=0)
    j = np.arange(ordered.shape[1])
    return np.median(ordered, axis=0), ordered[i, j], ordered[i + k, j]


def marker(lo, hi, pd):
    if lo > 0 or hi < 0:
        return "*"
    return "†" if pd >= 0.90 else "ns"


def display(value, low, high, metric):
    def fmt(number):
        if number == 0:
            return "0"
        digits = 4 if metric == "Solidity" else 3
        if abs(number) < 0.5 * 10**-digits:
            digits = math.ceil(-math.log10(abs(number)))
        return f"{number:+.{digits}f}".replace("-", "−")

    return f"{fmt(value)}  [{fmt(low)}, {fmt(high)}]"


def build_tables(draws: Path, width: Path | None = None):
    """Allow a corrected width archive to supersede the earlier width in draws/."""
    plan = list(contrast_plan())
    matrix = np.column_stack([row[3] for row in plan])
    groups, contrasts = [], []
    for metric, (name, unit, panels) in OUTCOMES.items():
        path = (
            width
            if metric == WIDTH and width is not None
            else draws / (metric + ".npz")
        )
        samples = load_groups(path, metric)
        center, lo, hi = summarize(samples)
        label = "Minimum Feret diameter" if metric == WIDTH else name
        if unit:
            label += f" ({unit})"
        for c, panel in enumerate(panels):
            # Left to right across the plotted violins, including the reversed TA pair.
            for g, m in ((0, 0), (1, 0), (1, 1), (0, 1)):
                idx = 4 * g + 2 * m + c
                groups.append(
                    {
                        "Panel": panel,
                        "Measure": label,
                        "Compartment": REGIONS[c],
                        "Muscle": MUSCLES[m],
                        "Genotype": GENOTYPES[g],
                        "Posterior median": center[idx],
                        "95% HDI lower": lo[idx],
                        "95% HDI upper": hi[idx],
                    }
                )
        differences = samples @ matrix
        center, lo, hi = summarize(differences)
        positive = (differences > 0).mean(axis=(0, 1))
        direction = np.maximum(positive, 1 - positive)
        for i, (page, contrast, stratum, _) in enumerate(plan):
            contrasts.append(
                {
                    "figure": page,
                    "metric": metric,
                    "outcome": name,
                    "unit": unit,
                    "contrast": contrast,
                    "stratum": stratum,
                    "median": center[i],
                    "hdi_low": lo[i],
                    "hdi_high": hi[i],
                    "probability_of_direction": direction[i],
                    "marker": marker(lo[i], hi[i], direction[i]),
                    "display": display(center[i], lo[i], hi[i], metric),
                }
            )
    # Preserve the order of the seven measures and their strata on each page.
    contrasts.sort(key=lambda row: row["figure"])
    return groups, contrasts


def write_tables(folder, groups, contrasts):
    for filename, rows, encoding, eol in (
        ("Violin_estimates.csv", groups, "utf-8-sig", "\r\n"),
        ("Supplementary_values.csv", contrasts, "utf-8", "\n"),
    ):
        with (folder / filename).open("x", encoding=encoding, newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator=eol)
            writer.writeheader()
            writer.writerows(rows)


def verify(folder):
    for name, known in PUBLISHED.items():
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != known:
            raise ValueError(
                f"{name} differs from the corrected study. Check draw versions and cell order."
            )
