"""Publish the optional 4+2 false-positive review alongside, never over, the cohort."""

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dmd_1x.pipeline.dataset import save_json, sha
from dmd_1x.tests.comparisons.triage_crops import BASE, KEY, OUT, REPORT, SEED
from dmd_1x.tests.comparisons.triage_screen import ALT, BROAD, SCORES, verify_result

HERE = Path(__file__).resolve().parent


def reason(r):
    notes = []
    if r.aligned:
        notes.append("Aligned internal and surrounding lines")
    if r.continuity > 0.08:
        notes.append("texture continues across the edge")
    if r.texture < 1.85:
        notes.append("low internal variation")
    if r.bright < 0.01:
        notes.append("few bright pixels")
    if r.solidity < 0.9:
        notes.append("indented outline")
    if pd.isna(r.rim):
        notes.append("limited clear space around the edge")
    elif r.rim_fraction < 0.45:
        notes.append("weak dark rim")
    elif r.rim_fraction > 0.65:
        notes.append("distinct dark rim")
    if r.iou > 0.70:
        notes.append("strong overlap across scales")
    if not notes:
        notes.append("No prominent individual cue")
    return ", ".join(notes).capitalize() + "."


def compare(df, folder, column, name):
    before, after = [pd.read_csv(d / "animals.csv") for d in (BASE, folder)]
    cols = ["genotype", "rat", "muscle", "view", "compartment"]
    metrics = ["count", "area_um2", "density", "fraction", "mito_um2"]
    table = before[cols + metrics].merge(
        after[cols + metrics], on=cols, suffixes=("_original", "_preview"), validate="1:1"
    )
    if len(table) != 60 or not np.allclose(table.area_um2_original, table.area_um2_preview):
        raise ValueError("Check denominators")
    table["removed"] = table.count_original - table.count_preview
    pooled = table[table["view"] == "pooled"]
    if pooled.removed.sum() != df[column].sum():
        raise ValueError("Pooled counts disagree with screen")
    table.to_csv(REPORT / f"{name}_counts.csv", index=False)
    groups = pooled.groupby(["muscle", "genotype"])
    means = groups[
        ["density_original", "density_preview", "fraction_original", "fraction_preview"]
    ].mean()
    means["removed"] = groups.removed.sum()
    means["original"] = groups.count_original.sum()
    print(means.to_string(), flush=True)
    return means.reset_index().to_dict("records")


def feature_summary(df):
    z = df[df.v.isin(["T", "F"])]
    rows = []
    for col in (
        "texture",
        "contrast",
        "alignment",
        "parallel",
        "bright",
        "circularity",
        "top_width",
        "rim_fraction",
        "solidity",
        "dark_rim",
        "continuity",
        "iou",
        "coherence",
        "boundary_step",
    ):
        g = z.dropna(subset=[col])
        rows.append(
            {
                "feature": col,
                "median_likely_fp": g[g.v == "F"][col].median(),
                "median_likely_mito": g[g.v == "T"][col].median(),
                "auc_higher_is_fp": roc_auc_score(g.v == "F", g[col]),
                "available": len(g),
            }
        )
    pd.DataFrame(rows).to_csv(REPORT / "feature_summary.csv", index=False)


def run():
    df = pd.read_csv(SCORES)
    verify_result(df)
    verify_result(df, BROAD, "expanded")
    crops = pd.read_csv(OUT / "crops.csv")

    def check(row):
        if sha(REPORT / row.thumb) != row.jpg_sha:
            raise ValueError(f"Crop changed at {row.thumb}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check, crops.itertuples()))
    df = df.merge(crops, on=KEY, validate="1:1")
    if len(df) != 7953:
        raise ValueError("Incomplete gallery")
    df.loc[df.expanded & ~df.proposed, "action"] = "extra"
    selected = df.groupby("action", group_keys=False).sample(n=24, random_state=SEED + 8)
    df["mini"] = df.index.isin(selected.index)
    df["visual"] = df.v.map(
        {"T": "Likely mitochondrial material", "U": "Uncertain", "F": "Likely false positive"}
    ).fillna("No crop assessment")
    df.loc[(df.a == "M") & (df.b == "M"), "visual"] = "Likely muscle tissue"
    df["reason"] = [reason(r) for r in df.itertuples()]
    df["review_link"] = [f"index.html#{r.field_id}/{r.Id}" for r in df.itertuples()]
    df.drop(columns=["outline", "jpg_sha"]).to_csv(REPORT / "scores.csv", index=False)
    feature_summary(df)
    summary = {
        "cohort": "../../cohort/4-2/",
        "groups": compare(df, ALT, "proposed", "preview"),
        "expanded": compare(df, BROAD, "expanded", "expanded"),
    }
    keys = KEY + [
        "rat",
        "genotype",
        "muscle",
        "compartment",
        "scale_votes",
        "score",
        "action",
        "reason",
        "area",
        "circularity",
        "texture",
        "contrast",
        "alignment",
        "bright",
        "rim",
        "thumb",
        "outline",
        "width_um",
        "solidity",
        "rim_fraction",
        "continuity",
        "iou",
        "priority",
        "visual",
        "v",
        "mini",
        "aligned",
    ]
    # Browser JSON uses null for an unavailable rim rather than a spurious zero.
    rows = df[keys].to_json(orient="records", double_precision=6)
    digest = hashlib.sha256((rows + sha(OUT / "crops.csv")).encode()).hexdigest()[:14]
    meta = {"version": "4-2-" + digest, "summary": summary}
    payload = json.dumps(meta, allow_nan=False)[:-1] + ',"rows":' + rows + "}"
    (REPORT / "data.js").write_text("window.TRIAGE=" + payload + ";\n")
    shutil.copyfile(HERE / "triage.html", REPORT / "index.html")
    shutil.copyfile(HERE / "triage_methods.md", REPORT / "methods.md")
    shutil.copyfile(OUT / "ablation.csv", REPORT / "ablation.csv")
    shutil.copyfile(OUT / "proposed_exclusions.csv", REPORT / "proposed_exclusions.csv")
    for folder, sub in [(ALT, "preview"), (BROAD, "expanded")]:
        (REPORT / sub).mkdir(exist_ok=True)
        for name in ("animals", "measurements_cleaned", "spatial", "fields", "paired", "contrasts"):
            shutil.copyfile(folder / f"{name}.csv", REPORT / f"{sub}/{name}.csv")
    save_json(
        OUT / "screen_run.json",
        {
            "version": meta["version"],
            "source_hashes": json.loads((OUT / "sources.json").read_text()),
            "screen": sha(SCORES),
            "preview": sha(ALT / "measurements_cleaned.csv"),
            "expanded": sha(BROAD / "measurements_cleaned.csv"),
            "scores": sha(REPORT / "scores.csv"),
        },
    )
    print(REPORT, meta["version"])


if __name__ == "__main__":
    run()
