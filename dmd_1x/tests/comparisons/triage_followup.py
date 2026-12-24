"""Complete blinded assessment of the review tier, mixed with lower-concern controls."""

import numpy as np
import pandas as pd

from .triage_crops import KEY, OUT, SEED, sheets


def followup_key(df, dev, audit):
    used = pd.concat([dev[KEY], audit[KEY]]).set_index(KEY)
    unseen = df[~df.set_index(KEY).index.isin(used.index)]
    check = unseen[unseen.action == "check"]
    controls = unseen[unseen.action == "keep"].sample(frac=1, random_state=SEED + 4)
    # Include underrepresented, single-scale lower-concern profiles for inspection.
    controls = controls.groupby("scale_votes").head(58)
    key = pd.concat([check, controls])[KEY].sample(frac=1, random_state=SEED + 5).copy()
    key["code"] = np.arange(1, len(key) + 1)
    return key


if __name__ == "__main__":
    df, dev, audit, crops = (
        pd.read_csv(OUT / f"{name}.csv") for name in ("ranked", "key", "audit_key", "crops")
    )
    key = followup_key(df, dev, audit)
    key.to_csv(OUT / "followup_key.csv", index=False)
    print(len(key), flush=True)
    sheets(key.merge(crops, on=KEY, validate="1:1"), "followup")
