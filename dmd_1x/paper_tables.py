"""Export the manuscript's six tables from the image-summary posterior estimates."""

from math import isfinite
from pathlib import Path

import pandas as pd


FIT_SUMMARIES = {
    "pooled": "hierarchical_bayes_muscle_no_compartment_statistics_image_summary.csv",
    "muscle": "hierarchical_bayes_muscle_statistics_image_summary.csv",
    "genotype": "hierarchical_bayes_statistics_image_summary.csv",
}
WT = "Wildtype"
DMD = "Duchenne_Muscular_Dystrophy"
MUSCLES = ("Extraocular Muscle", "Tibialis Anterior")
REGIONS = ("Sub-sarcolemmal (SS)", "Intermyofibrillar (IMF)")
FERET = "Minimum_Feret_Diameter_mean"
COUNT = "Density"
SOLIDITY = "Solidity_mean"
SPACING = "5NND_center_mean"
PAIR = "Pair_Correlation_integral"
AREA = "Corrected_area_mean"
CIRCULARITY = "Circularity_mean"
ELONGATION = "Elongation_mean"
VORONOI = "Voronoi_Cell_Area_center_mean"
CV = "Voronoi_Cell_Area_center_cv"

# Lengths in µm, areas in µm², and pair-correlation on the plotted ×10³ scale.
DIVISORS = {FERET: 1000, SPACING: 1000, PAIR: 1000, AREA: 1_000_000, VORONOI: 1_000_000}

# Source, strata, regions and manuscript panel order for Tables 1–6.
TABLES = (
    ("pooled", (WT,), ("All compartments",), (
        ("2E", FERET), ("2F", SOLIDITY), ("2G", COUNT), ("2H", SPACING), ("2I", PAIR),
        ("AF1A", AREA), ("AF1B", CIRCULARITY), ("AF1C", ELONGATION), ("AF1D", VORONOI), ("AF1E", CV),
    )),
    ("muscle", (WT,), REGIONS, (
        ("3B", FERET), ("3C", SOLIDITY), ("3D", COUNT), ("3E", PAIR),
        ("AF2A", AREA), ("AF2B", CIRCULARITY), ("AF2C", ELONGATION), ("AF2D", SPACING),
        ("AF2E", CV), ("AF2F", VORONOI),
    )),
    ("genotype", MUSCLES, REGIONS, (
        ("4I", FERET), ("4K", SOLIDITY), ("4M", CIRCULARITY), ("AF3A", AREA), ("AF3C", ELONGATION),
    )),
    ("muscle", (DMD,), REGIONS, (
        ("4J", FERET), ("4L", SOLIDITY), ("4N", CIRCULARITY), ("AF3B", AREA), ("AF3D", ELONGATION),
    )),
    ("genotype", MUSCLES, REGIONS, (
        ("5E", COUNT), ("5G", SPACING), ("AF4A", PAIR), ("AF4C", CV),
    )),
    ("muscle", (DMD,), REGIONS, (
        ("5F", COUNT), ("5H", SPACING), ("AF4B", PAIR), ("AF4D", CV),
    )),
)


def export_tables(input_dir: Path, output_dir: Path) -> None:
    summaries = {}
    for source, filename in FIT_SUMMARIES.items():
        fits = pd.read_csv(input_dir / filename).set_index(["muscle", "compartment", "metric"])
        if not fits.index.is_unique:
            raise ValueError(f"Duplicate fits in {filename}")
        summaries[source] = fits

    tables = []
    for source, groups, regions, panels in TABLES:
        rows = []
        contrast = "DMD - WT" if source == "genotype" else "TA - EOM"
        for panel, metric in panels:
            divisor = DIVISORS.get(metric, 1)
            for group in groups:
                for region in regions:
                    key = (group, region, metric)
                    if key not in summaries[source].index:
                        raise ValueError(f"Missing fit in {FIT_SUMMARIES[source]}: {key}")
                    fit = summaries[source].loc[key]
                    estimates = (fit.delta_median, fit.delta_median_hdi_low, fit.delta_median_hdi_high, fit.delta_median_pd)
                    if not all(isfinite(value) for value in estimates):
                        raise ValueError(f"Incomplete posterior estimates in {FIT_SUMMARIES[source]}: {key}")
                    low = fit.delta_median_hdi_low / divisor
                    high = fit.delta_median_hdi_high / divisor
                    symbol = "ns"
                    if low > 0 or high < 0:
                        symbol = "*"
                    elif fit.delta_median_pd >= 90:
                        symbol = "†"
                    rows.append({
                        "metric": metric, "panel": panel, "contrast": contrast,
                        "group": group, "region": region, "delta": fit.delta_median / divisor,
                        "HDI_low": low, "HDI_high": high, "pd_percent": fit.delta_median_pd,
                        "symbol": symbol,
                    })
        tables.append(pd.DataFrame(rows))

    output_dir.mkdir(parents=True, exist_ok=True)
    for number, table in enumerate(tables, 1):
        table.to_csv(output_dir / f"Table_{number}.csv", index=False)
        print(f"Table {number}: {len(table)} comparisons", flush=True)
