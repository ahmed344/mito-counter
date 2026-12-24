"""Cross-fitted candidate review. No edits to cohort inputs, eligibility or measurements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dmd_1x.pipeline.dataset import save_json, sha

from .triage_crops import BASE, KEY, OUT, SEED, primary, sample, sheets

HERE = Path(__file__).resolve().parent
PROPOSED = [
    "texture",
    "rel_texture",
    "bright",
    "contrast",
    "light_tail",
    "circularity",
    "parallel",
    "precise",
]
ADDED = ["solidity", "rim_fraction", "boundary_step", "coherence", "boundary_direction", "rel_band"]
SCALES = ["dual", "iou", "only4"]
ALL = PROPOSED + ADDED + SCALES


def calls(key, prefix):
    """AI impressions. M is a muscle mimic, F an alternative apparent FP."""
    key = key.sort_values("code").copy()
    if key.duplicated(KEY).any() or key.code.tolist() != list(range(1, len(key) + 1)):
        raise ValueError("Invalid review key")
    for s in ("a", "b"):
        lines = (HERE / f"{prefix}_{s}.txt").read_text().splitlines()
        codes = ["".join(line.split()) for line in lines]
        if [len(c) for c in codes] != [min(24, len(key) - i) for i in range(0, len(key), 24)]:
            raise ValueError("Crops and calls do not match")
        key[s] = list("".join(codes))
        if not key[s].isin(list("UTFM")).all():
            raise ValueError("Unknown code")
    a, b = key.a.replace("M", "F"), key.b.replace("M", "F")
    key["v"] = np.where(a == b, a, "U")
    return key


def classify(df):
    # A high score alone is insufficient. Preserve dual-scale and ambiguous profiles.
    aligned = (
        (df.alignment > 0.93)
        & (df.coherence > 0.15)
        & (df.outer_coherence > 0.12)
        & (df.rim_fraction < 0.5)
    )
    weak = (df.score >= 0.75) & (df.texture < 1.85) & (df.solidity < 0.9)
    flag = (
        (df.dual == 0)
        & (df.iou < 0.20)
        & (df.rim_fraction < 0.5)
        & (df.contrast < 1.0)
        & ((aligned & (df.score >= 0.45)) | weak)
    )
    check = (df.score >= 0.20) | df.rim.isna()
    return np.select([flag, check], ["flag", "check"], default="keep"), aligned


def crossfit(df, train, columns):
    """Fit a different standardized, regularized model for each held-out rat."""
    scores = np.full(len(df), np.nan)
    fits = {}
    for rat in sorted(df.rat.unique()):
        data = train[train.rat != rat]
        test = df.rat == rat
        pipe = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.25)
        )
        pipe.fit(data[columns], (data.v == "F").astype(int))
        scores[test] = pipe.predict_proba(df.loc[test, columns])[:, 1]
        fits[rat] = {
            "trained_on": sorted(data.rat.unique()),
            "n": len(data),
            "columns": columns,
            "median": pipe[0].statistics_.tolist(),
            "mean": pipe[1].mean_.tolist(),
            "std": pipe[1].scale_.tolist(),
            "weights": pipe[2].coef_[0].tolist(),
            "intercept": float(pipe[2].intercept_[0]),
        }
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model score")
    return scores, fits


def inputs():
    source = json.loads((OUT / "sources.json").read_text())
    if not all(sha(BASE / k) == v for k, v in source.items()):
        raise ValueError("Cohort changed since crop generation")
    raw = primary()
    key = sample(raw)
    pd.testing.assert_frame_equal(key.reset_index(drop=True), pd.read_csv(OUT / "key.csv"))
    data = raw[KEY + ["rat", "genotype", "muscle", "compartment", "scale_votes"]]
    df = data.merge(pd.read_csv(OUT / "features.csv"), on=KEY, validate="1:1")
    if len(df) != len(raw):
        raise ValueError("Feature and measurement IDs differ")
    df["precise"] = np.exp((df.alignment.clip(upper=1) - 1) / 0.045) * np.sqrt(
        df.outer_coherence * df.coherence
    )
    df["only4"] = (df.scale_votes == "4").astype(int)
    return df, calls(key, "triage")


def audit_key(df, dev):
    unseen = df[~df.set_index(KEY).index.isin(dev.set_index(KEY).index)]
    strata = []
    for kind, n in [("flag", None), ("check", 144), ("keep", 216)]:
        group = unseen[unseen.action == kind]
        if n is not None:
            group = group.sample(n=n, random_state=SEED + 2)
        strata.append(group[KEY])
    key = pd.concat(strata).sample(frac=1, random_state=SEED + 3).copy()
    key["code"] = np.arange(1, len(key) + 1)
    return key


def run():
    df, dev = inputs()
    train = dev[dev.v != "U"].merge(df, on=KEY, validate="1:1")
    results = []
    for name, cols in [
        ("scale support", SCALES),
        ("proposed", PROPOSED),
        ("proposed + shape and boundary features", PROPOSED + ADDED),
        ("all", ALL),
    ]:
        scores, fits = crossfit(df, train, cols)
        df["score"] = scores
        z = dev.merge(df, on=KEY, validate="1:1")
        z = z[z.v != "U"]
        results.append({"model": name, "auc": roc_auc_score(z.v == "F", z.score)})
    df["action"], df["aligned"] = classify(df)
    print(results, df.action.value_counts(), flush=True)
    pd.DataFrame(results).to_csv(OUT / "comparison.csv", index=False)
    save_json(OUT / "folds.json", fits)
    df.to_csv(OUT / "ranked.csv", index=False)
    dev.merge(df, on=KEY).to_csv(OUT / "development.csv", index=False)
    key = audit_key(df, dev)
    key.to_csv(OUT / "audit_key.csv", index=False)
    crops = pd.read_csv(OUT / "crops.csv")
    sheets(key.merge(crops, on=KEY, validate="1:1"), "audit")
    print(len(key), flush=True)


if __name__ == "__main__":
    run()
