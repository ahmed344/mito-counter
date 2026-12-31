"""Construct each final model directly from the two corrected measurement tables."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

RATS = tuple(f"{g}_S{n}" for g in ("WT", "DMD") for n in range(1, 4))
CONDITIONS = tuple((m, c) for m in ("EOM", "TA") for c in ("SS", "IMF"))
BASIS = np.array([[1, 1, 1, 1], [-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]]) * 0.5


@dataclass(frozen=True)
class Model:
    column: str
    family: str
    kind: int
    center: float
    scale: float
    dispersion: tuple[float, ...]
    seed: int
    tune: int
    draws: int
    target: float
    depth: int | None
    archive: str
    prediction_index: int

    @property
    def profile(self):
        return self.kind != 5

    @property
    def mixture(self):
        return self.kind in (0, 1, 7)

    def link(self, x):
        return logit(x) if self.kind in (0, 1) else np.log(x)


# The order and seeds are fixed for the adopted fits. A depth of None uses
# the nutpie 0.16.8 default, as in the original sampling call.
MODELS = {
    "Minimum_Feret_Diameter": Model(
        "feret_um",
        "Two gammas",
        7,
        0.45,
        0.28,
        (0.33, 0.43, 0.18, 1.10),
        418389,
        3500,
        4200,
        0.97,
        12,
        "w_gmix_-1_1.npz",
        0,
    ),
    "Elongation": Model(
        "normalized",
        "Two logit-normals",
        0,
        0.34,
        0.30,
        (0.60, 0.55, 0.30, -0.25),
        129442,
        3000,
        3500,
        0.97,
        None,
        "Elongation_mixture_repeat.npz",
        11,
    ),
    "Solidity": Model(
        "solidity",
        "Rounded logit-normal mixture",
        1,
        0.95,
        0.55,
        (0.36, 0.52, 0.50, 1.30),
        128431,
        1800,
        1800,
        0.93,
        None,
        "Solidity_main.npz",
        2,
    ),
    "Circularity": Model(
        "circularity",
        "Rounded logit-normal mixture",
        1,
        0.60,
        0.31,
        (0.22, 0.39, 0.50, 0.82),
        128432,
        1800,
        1800,
        0.93,
        None,
        "Circularity_main.npz",
        3,
    ),
    "Profile_density": Model(
        "density",
        "NB2 with area offset",
        5,
        0.30,
        0.52,
        (6.0,),
        128433,
        1800,
        1800,
        0.93,
        None,
        "Profile_density_main.npz",
        7,
    ),
    "NND": Model(
        "nnd_um",
        "Two gammas",
        7,
        0.65,
        0.33,
        (0.35, 0.35, 0.23, 0.55),
        417369,
        2150,
        2400,
        0.945,
        11,
        "n_gmix_-1_0.npz",
        2,
    ),
    "Voronoi_Cell_Area": Model(
        "voronoi_um2",
        "Lognormal",
        2,
        2.0,
        0.54,
        (0.8,),
        128437,
        1800,
        1800,
        0.93,
        None,
        "Voronoi_Cell_Area_main.npz",
        6,
    ),
}


@dataclass
class Design:
    model: Model
    d: np.ndarray
    q: np.ndarray
    field: np.ndarray
    fi: np.ndarray
    n: np.ndarray
    h: np.ndarray
    cell: np.ndarray
    b: np.ndarray
    y: np.ndarray
    exposure: np.ndarray

    @property
    def key(self):
        """Hash the actual ordered observations and field design for replay."""
        digest = sha256()
        for array in (self.field, self.n, self.h, self.cell, self.b, self.y, self.exposure):
            data = np.asarray(array, dtype="<f8" if array.dtype.kind == "f" else "<i8")
            digest.update(data.tobytes())
        return digest.hexdigest()


def read_tables(folder: Path):
    """Validate the article cohort and use the adopted precision for each column."""
    path = folder / "measurements_cleaned.csv"
    profiles = pd.read_csv(path).query("view == 'primary'").copy()
    fields = pd.read_csv(folder / "fields.csv").query("view == 'primary'").copy()
    # The width correction used round-trip precision. Earlier fits used the
    # standard pandas reader. Preserve that distinction for numerical replay.
    widths = pd.read_csv(path, usecols=["view", "feret_um"], float_precision="round_trip")
    profiles["feret_um"] = widths.loc[profiles.index, "feret_um"]
    if len(fields) != 498 or sorted(fields.field_id) != list(range(1, 499)):
        raise ValueError("Expected the 498 distinct fields in the study")
    if len(profiles) != 11033 or profiles.duplicated(["field_id", "Id"]).any():
        raise ValueError("Expected 11,033 primary profiles with unique field and label IDs")
    if fields.compartment.value_counts().to_dict() != {"SS": 253, "IMF": 245}:
        raise ValueError("Unexpected compartment counts")
    if (
        set(fields.rat) != set(RATS)
        or not fields.rat.eq(fields.genotype + "_" + fields["sample"]).all()
        or fields.component.isna().any()
        or fields.groupby("component").rat.nunique().max() != 1
        or fields.groupby("component").muscle.nunique().max() != 1
    ):
        raise ValueError("Inconsistent field assignments")
    labels = ["rat", "genotype", "sample", "muscle", "compartment", "component"]
    assigned = fields.set_index("field_id").reindex(profiles.field_id)
    if not np.array_equal(assigned[labels].values, profiles[labels].values):
        raise ValueError("Profile grouping disagrees with field metadata")
    counts = profiles.groupby("field_id").size().reindex(fields.field_id, fill_value=0)
    if not np.array_equal(fields["count"], counts) or fields.loc[
        fields["count"].eq(0), "field_id"
    ].tolist() != [66]:
        raise ValueError("Inconsistent profile counts or missing zero-count field")
    if not (np.isfinite(fields.area_um2) & (fields.area_um2 > 0)).all() or not np.allclose(
        fields.density, fields["count"] / fields.area_um2, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("Invalid tissue area or profile density")
    profiles["normalized"] = 1 - profiles.minor_um / profiles.major_um
    if not profiles.normalized.between(0, 1, inclusive="neither").all():
        raise ValueError("Expected normalised elongation between 0 and 1")
    if profiles.nnd_um.count() != 8180 or not np.array_equal(
        profiles.groupby("field_id").nnd_um.count().reindex(fields.field_id, fill_value=0),
        fields.n_nnd_um,
    ):
        raise ValueError("Expected 8,180 eligible nearest neighbours")
    return fields, profiles


def build(model: Model, fields, profiles):
    """Pack design rows for the analytic sampler in the original coordinate order."""
    inst = model.profile
    obs = (
        (profiles if inst else fields)
        .dropna(subset=[model.column])
        .sort_values(["field_id", "Id"] if inst else ["field_id"])
    )
    y = obs[model.column].to_numpy(dtype=float)
    expected = 8180 if model.column == "nnd_um" else (11033 if inst else 498)
    if (
        len(y) != expected
        or not np.isfinite(y).all()
        or np.any(y < 0)
        or (inst and model.kind != 1 and np.any(y == 0))
    ):
        raise ValueError(f"Invalid or missing observations for {model.column}")
    if model.kind == 1 and (np.any(y > 1) or not np.allclose(y, y.round(3), atol=1e-8, rtol=0)):
        raise ValueError("Rounded observations must be on the 0.001 grid in [0, 1]")
    field, fi, n = np.unique(obs.field_id, return_inverse=True, return_counts=True)
    ff = fields.set_index("field_id").loc[field]
    components, b = np.unique(ff.component, return_inverse=True)
    nf, ng = len(n), len(components)
    rat = np.array([RATS.index(r) for r in ff.rat])
    cond = np.array([CONDITIONS.index(c) for c in zip(ff.muscle, ff.compartment)])
    h, cell = 4 * rat + cond, (rat // 3) * 4 + cond
    if len(np.unique(h)) != 24:
        raise ValueError("Missing a rat, muscle and compartment combination")
    exposure = np.ones(nf) if inst else ff.area_um2.to_numpy()
    s, anchor = model.scale, model.link(model.center)
    # First 24 entries are rat locations, then variance coordinates, followed
    # by cell-specific dispersion/mixture parameters. The remaining entries
    # are standardised component and (for profiles) field effects.
    priors = [(anchor, 3 * s)] * 24
    priors.extend((np.log(s * fac), 0.70) for fac in (1.0, 0.75, 0.75, 0.65))
    priors.append((np.log(0.45 * s), 0.85))
    if inst:
        priors.append((np.log(0.65 * s), 0.85))
    if model.mixture:
        sd, gap, p, shift = model.dispersion
        for prior in [(np.log(sd), 0.45), (np.log(gap), 0.55), (logit(p), 1.0), (shift, 0.48)]:
            priors.extend([prior] * 8)
    else:
        priors.extend([(np.log(model.dispersion[0]), 0.75)] * 8)
    st = len(priors)
    base = 5 + st + nf
    d = np.zeros((base + (len(y) if model.mixture else 0), 8))
    d[0] = len(d), model.kind, nf, int(inst), anchor, s, st, ng
    d[1:5, :4] = BASIS
    d[5 : 5 + st, 0] = np.asarray(priors)[:, 0]
    d[5 : 5 + st, 1] = 1 / np.asarray(priors)[:, 1] ** 2
    if model.kind == 7:
        d[5 + st - 32 : 5 + st, 1] = np.repeat([0.45, 0.55, 1.0, 0.48], 8) ** (-2.0)
        d[base:, 0], d[base:, 1] = y, np.log(y)
    elif model.kind == 1:
        d[base:, 0] = np.maximum(-1.0e4, logit(np.maximum(0, y - 0.0005)))
        d[base:, 1] = np.minimum(1.0e4, logit(np.minimum(1, y + 0.0005)))
    elif model.kind == 0:
        d[base:, 0] = logit(y)
    for i, start in enumerate(n.cumsum() - n):
        row = d[5 + st + i]
        row[:4] = h[i], cell[i], b[i] + st, n[i]
        if model.mixture:
            row[4] = base + start
        elif model.kind == 2:
            z = np.log(y[start : start + n[i]])
            row[4:6] = np.mean(z), np.var(z) * n[i]
        elif model.kind == 5:
            row[4:6] = round(y[i] * exposure[i]), np.log(exposure[i])
    q = np.zeros(st + ng + nf * inst)
    q[:st] = d[5 : 5 + st, 0]
    for j in range(24):
        values = y[h[fi] == j]
        q[j] = model.link(np.median(values) if inst else np.mean(values))
        if model.mixture:
            q[j] += 0.74 * p * shift if model.kind == 7 else p * shift * 0.74
    if not np.isfinite(d).all() or not np.isfinite(q).all():
        raise ValueError("Invalid prior parameters or initialization")
    return Design(model, d, q, field, fi, n, h, cell, b, y, exposure)
