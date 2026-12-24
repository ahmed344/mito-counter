"""Refine the screen and run an isolated sensitivity analysis with conservative exclusions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dmd_1x.pipeline.dataset import BASELINE, HERE, inventory, save_json, sha

from .triage import ADDED, ALL, PROPOSED, SCALES, audit_key, calls, crossfit, inputs
from .triage_crops import BASE, KEY, OUT
from .triage_followup import followup_key
from .triage_residual import residual_key

REFINED = ALL + ["dark_rim", "continuity", "excess_continuity", "low"]
ALT = OUT / "conservative"
BROAD = OUT / "expanded"
# Keep exploratory reruns separate from the frozen inputs to expanded_review.
SCORES = OUT / "screen_scores.csv"


def reviewed(df, dev):
    audit = calls(audit_key(df, dev), "triage_audit")
    followup = calls(followup_key(df, dev, audit), "triage_followup")
    residual = calls(residual_key(df, pd.concat([dev, audit, followup])), "triage_residual")
    groups = {"development": dev, "audit": audit, "followup": followup, "residual": residual}
    for name, g in groups.items():
        key = "key" if name == "development" else f"{name}_key"
        expected = pd.read_csv(OUT / f"{key}.csv")
        pd.testing.assert_frame_equal(g[expected.columns].reset_index(drop=True), expected)
    visual = pd.concat([g.assign(batch=k) for k, g in groups.items()], ignore_index=True)
    if visual.duplicated(KEY).any():
        raise ValueError("Duplicate review identities")
    return visual


def priority(df):
    return (
        (df.score >= 0.85)
        & (df.only4 == 1)
        & (df.iou < 0.20)
        & (df.dark_rim < 1.50)
        & (df.rim_fraction < 0.55)
        & (df.contrast < 1.0)
    )


def decisions(df):
    """Keep uncertainty and disagreement out of the conservative sensitivity run."""
    df["priority"] = priority(df)
    if df.loc[df.priority | (df.initial_action != "keep"), "v"].isna().any():
        raise ValueError("Incomplete visual review of candidates")
    df["proposed"] = df.priority & (df.v == "F")
    df["expanded"] = df.v == "F"
    df["action"] = np.select(
        [df.proposed, (df.initial_action != "keep") | df.priority | (df.v == "F")],
        ["flag", "check"],
        default="keep",
    )
    return df


def screen():
    data, dev = inputs()
    df = pd.read_csv(OUT / "ranked.csv").merge(
        pd.read_csv(OUT / "lines.csv"), on=KEY, validate="1:1"
    )
    pd.testing.assert_frame_equal(data.reset_index(drop=True), df[data.columns], check_exact=False)
    reviews = reviewed(df, dev)
    df = df.merge(reviews, on=KEY, how="left", validate="1:1")
    df.rename(columns={"score": "initial_score", "action": "initial_action"}, inplace=True)
    training = df[df.batch.isin(["development", "audit"]) & df.v.isin(["T", "F"])]
    comparison = []
    for model, fields in [
        ("Scales alone", SCALES),
        ("Proposed features", PROPOSED),
        ("With shape and edge features", PROPOSED + ADDED),
        ("With scale support", ALL),
        ("Refined", REFINED),
    ]:
        df["score"], fits = crossfit(df, training, fields)
        for group in ("development", "audit", "followup", "residual"):
            g = df[(df.batch == group) & df.v.isin(["T", "F"])]
            comparison.append(
                {
                    "model": model,
                    "batch": group,
                    "n_F": (g.v == "F").sum(),
                    "n_T": (g.v == "T").sum(),
                    "auc": roc_auc_score(g.v == "F", g.score) if g.v.nunique() == 2 else None,
                }
            )
    pd.DataFrame(comparison).to_csv(OUT / "ablation.csv", index=False)
    save_json(OUT / "refined_folds.json", fits)
    df = decisions(df)
    print(pd.crosstab(df.priority, df.v), pd.crosstab(df.action, df.v.fillna("-")), flush=True)
    df.to_csv(SCORES, index=False)
    df[df.proposed].to_csv(OUT / "proposed_exclusions.csv", index=False)
    return df


def verify_sources():
    def check(row):
        folder = BASELINE / f"{row.pop('field_id'):04d}"
        if any(sha(folder / f) != v for f, v in row.items()):
            raise ValueError(f"Changed data in {folder}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check, pd.read_csv(OUT / "field_hashes.csv").to_dict("records")))
    # Keep visual calls tied to the exact images and ordering reviewed.
    manifest = json.loads((HERE / "triage_review_hashes.json").read_text())
    for name, value in manifest.items():
        if sha(OUT / name) != value:
            raise ValueError(f"New blinded review required for {name}")


def verify_result(df, folder=ALT, column="proposed"):
    old = pd.read_csv(BASE / "measurements.csv").fillna("")
    new = pd.read_csv(folder / "measurements.csv").fillna("")
    drop = ["exclusion", "sensitivity_exclusion"]
    pd.testing.assert_frame_equal(old.drop(columns=drop), new.drop(columns=drop))
    proposed = set(df.loc[df[column]].set_index(KEY).index)
    if set(new[new.exclusion == "fp_screen"].set_index(KEY).index) != proposed:
        raise ValueError("Unexpected exclusions")
    other = new.exclusion != "fp_screen"
    pd.testing.assert_frame_equal(old[other], new[other])
    old = pd.read_csv(BASE / "measurements_cleaned.csv")
    new = pd.read_csv(folder / "measurements_cleaned.csv")
    old = old[~old.set_index(KEY).index.isin(proposed)]
    compared = KEY + ["view", "compartment", "profile_area_um2", "rat", "muscle", "mixed"]
    pd.testing.assert_frame_equal(old[compared].reset_index(drop=True), new[compared])
    fields = pd.read_csv(BASE / "fields.csv")
    alt = pd.read_csv(folder / "fields.csv")
    if not fields[["field_id", "view", "owned_tissue_px"]].equals(
        alt[["field_id", "view", "owned_tissue_px"]]
    ):
        raise ValueError("Changed fields or tissue")
    if (alt.owned_mito_px > fields.owned_mito_px).any():
        raise ValueError("Foreground unexpectedly increased")
    diff = fields.owned_mito_px - alt.owned_mito_px
    if not set(fields.loc[diff != 0, "field_id"]).issubset({i for i, j in proposed}):
        raise ValueError("Unrelated foreground changed")
    print(new.groupby("view").size(), flush=True)
    return new


def run(expanded=False):
    from dmd_1x.pipeline.analysis import analyze

    verify_sources()
    df = screen()
    folder, column = (BROAD, "expanded") if expanded else (ALT, "proposed")
    ids = frozenset(df[df[column]].set_index(KEY).index)
    fields, pairs = inventory()
    analyze(fields, pairs, BASELINE, folder, "4-2", screened_ids=ids)
    verify_result(df, folder, column)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    run(parser.parse_args().expanded)
