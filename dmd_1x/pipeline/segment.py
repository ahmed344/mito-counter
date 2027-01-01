"""Segment fields, applying the approved full-cohort review before persistence."""

import argparse
import importlib.metadata
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tifffile
import yaml
from skimage.exposure import rescale_intensity

from dmd_1x import study
from tiff_background_correct import shading_correct_flatfield

from .dataset import (
    BENCH,
    CONFIGS,
    HERE,
    INPUTS,
    PROJECT,
    SEED,
    SIZE,
    SOURCE,
    baseline_folder,
    inventory,
    inventory_matches,
    inventory_path,
    pilot,
    raw_plane,
    save_json,
    sha,
    write_table,
)

STUDY = HERE.parent / "mitonet_study.yaml"
WEIGHTS = PROJECT / "models" / study.MODEL_NAME


def write_tif(path, a):
    tmp = path.with_suffix(".tmp")
    tifffile.imwrite(
        tmp, a, photometric="minisblack", compression="zlib", compressionargs={"level": 1}
    )
    tmp.replace(path)


def prepare(row, *, destination=None, correct=None):
    from dmd_1x.dm3_to_tiff import _prepare_for_tiff

    d = baseline_folder(row) if destination is None else destination
    d.mkdir(exist_ok=True, parents=True)
    metadata = d / "input.json"
    if metadata.exists():
        if json.loads(metadata.read_text())["sha256"] != row["sha256"]:
            raise ValueError(f"Stale outputs in {d}")
        if (d / "corrected.tif").is_file() and (d / "native.tif").is_file():
            return d
    elif any(d.iterdir()):
        raise RuntimeError(f"Unidentified outputs in {d}")
    plane = raw_plane(row)
    save_json(metadata, row)
    raw, _ = _prepare_for_tiff(plane)
    write_tif(d / "native.tif", raw)
    pixels = correct(raw) if correct else reference_correction(raw)
    write_tif(d / "corrected.tif", pixels)
    return d


def reference_correction(raw):
    corrected, _, _ = shading_correct_flatfield(
        raw, sigma=400, eps=1e-6, background_downsample_factor=1
    )
    return normalize(corrected)


def normalize(corrected):
    bounds = tuple(np.percentile(corrected, (1, 99.8)))
    return rescale_intensity(corrected, in_range=bounds, out_range=(0, 255)).astype(np.uint8)


def source_file(d, factor):
    return d / f"labels_{factor}.tif"


def make_infer(cfg):
    """Keep the MitoNet engine alive across fields. Return masks in memory."""
    import torch

    import mitonet_infenence as net

    torch.manual_seed(SEED)
    model = net.load_torchscript(WEIGHTS).to("cuda").eval()
    engine = net.PanopticDeepLabEngine(model, **cfg["engine_params"], coarse_boundaries=True)
    channels = net.infer_input_channels(model)

    def infer(image, factor):
        labels = net.segment_at_scale(
            image,
            engine,
            downsample_factor=factor,
            in_channels=channels,
            device="cuda",
            **cfg["norms"],
        )
        if labels.shape != (SIZE, SIZE) or labels.max() >= 65536 or labels.min() < 0:
            raise RuntimeError(f"Invalid mask for factor {factor}")
        return labels.astype("uint16", copy=False)

    return infer


def run(candidate=None, limit=None, *, from_cache=False):
    import torch

    from . import early_filter

    if from_cache and candidate != early_filter.CONFIG:
        raise ValueError("The reviewed cache applies only to the 4-2 full run")
    if not torch.cuda.is_available():
        raise RuntimeError("The study requires CUDA")
    fields, pairs = inventory()
    study.check_weights(WEIGHTS)
    cfg = yaml.safe_load(STUDY.read_text())
    fingerprint = {
        "weights_sha256": study.MODEL_SHA256,
        "settings": cfg,
        "shared_code": sha(PROJECT / "mitonet_infenence.py"),
        "conversion": sha(HERE.parent / "dm3_to_tiff.py"),
        "illumination": sha(PROJECT / "tiff_background_correct.py"),
        "inventory": sha(inventory_path(SOURCE)),
        "overlaps": sha(SOURCE / "overlaps.tsv"),
        "torch": str(torch.__version__),
        "empanada": importlib.metadata.version("empanada-dl"),
        "gpu": torch.cuda.get_device_name(),
        "cv2": cv2.__version__,
        "protocol": 1,
    }
    settings = INPUTS / "protocol.json"
    if settings.exists():
        recorded = json.loads(settings.read_text())
        if inventory_matches(fingerprint["inventory"], recorded["inventory"]):
            recorded["inventory"] = fingerprint["inventory"]
        if recorded != fingerprint:
            raise ValueError("The environment or inputs changed. Use a new run directory.")
    if candidate == early_filter.CONFIG:
        # An empty output directory triggers fresh segmentation by default.
        # Delay loading the engine until the first field actually needs inference.
        engine = None

        def segment(image, factor):
            nonlocal engine
            if engine is None:
                engine = make_infer(cfg)
            return engine(image, factor)

        return early_filter.run(fields[:limit], segment, from_cache=from_cache)

    subset = pilot(fields)
    factors = CONFIGS[candidate] if candidate else (4, 1, 2, 8)
    rows = (fields if candidate else subset)[:limit]
    INPUTS.mkdir(exist_ok=True, parents=True)
    BENCH.mkdir(exist_ok=True, parents=True)
    if not settings.exists():
        save_json(settings, fingerprint)
    write_table(
        BENCH / "pilot.csv",
        [
            {k: r[k] for k in ("id", "path", "sha256", "nm", "rat", "muscle", "compartment")}
            for r in subset
        ],
    )
    print(
        "Validated",
        len(fields),
        "fields and",
        len(pairs),
        "pairs. Processing",
        len(rows),
        factors,
        flush=True,
    )
    cv2.setNumThreads(3)
    infer = make_infer(cfg)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool:
        # Keep the queue bounded so a failed scale doesn't start the entire study.
        futures = {i: pool.submit(prepare, row) for i, row in enumerate(rows[:8])}
        for i, row in enumerate(rows):
            d = futures.pop(i).result()
            if i + 8 < len(rows):
                futures[i + 8] = pool.submit(prepare, rows[i + 8])
            for factor in factors:
                path = source_file(d, factor)
                if path.exists():
                    continue
                labels = infer(tifffile.imread(d / "corrected.tif"), factor)
                write_tif(path, labels)
                print(
                    f"{i + 1}/{len(rows)} field {d.name} scale {factor} max ID {labels.max()} | "
                    f"{time.monotonic() - start:.1f}s peak CUDA {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--from-reviewed-cache", action="store_true")
    parser.add_argument(
        "--full", choices=CONFIGS, help="User-selected combination for the full rerun"
    )
    a = parser.parse_args()
    run(a.full, a.limit, from_cache=a.from_reviewed_cache)
