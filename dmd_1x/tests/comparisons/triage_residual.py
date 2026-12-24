"""Look for overlooked parallel muscle structure even with dual-scale support."""

import numpy as np
import pandas as pd

from .triage_crops import KEY, OUT, SEED, sheets


def residual_key(df, used):
    u = df[~df.set_index(KEY).index.isin(used.set_index(KEY).index)].copy()
    # Ignore scale support and morphology for this specific error search.
    u["pattern"] = (
        u.precise
        + 0.5 * u.continuity
        - 0.5 * u.rim_fraction
        - 0.2 * u.contrast
        - 0.2 * u.dark_rim
        - 0.12 * u.texture
    )
    target = u.nlargest(336, "pattern")
    controls = u.drop(index=target.index).sample(n=144, random_state=SEED + 6)
    key = pd.concat([target, controls])[KEY].sample(frac=1, random_state=SEED + 7).copy()
    key["code"] = np.arange(1, len(key) + 1)
    key["search"] = np.where(key.index.isin(target.index), "parallel", "control")
    return key


if __name__ == "__main__":
    df = pd.read_csv(OUT / "ranked.csv").merge(
        pd.read_csv(OUT / "lines.csv"), on=KEY, validate="1:1"
    )
    used = pd.concat(
        [pd.read_csv(OUT / f"{name}.csv") for name in ("key", "audit_key", "followup_key")]
    )
    key = residual_key(df, used)
    key.to_csv(OUT / "residual_key.csv", index=False)
    sheets(key.merge(pd.read_csv(OUT / "crops.csv"), on=KEY, validate="1:1"), "residual")
