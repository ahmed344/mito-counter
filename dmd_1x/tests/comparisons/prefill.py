"""Exact float32 illumination for the current 4096 px DMD acquisitions."""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2 as cv
import numpy as np
import tifffile
import torch
import triton
import triton.language as tl

from dmd_1x.pipeline.dataset import (
    BASELINE,
    INPUTS,
    SIZE,
    baseline_folder,
    inventory,
    pilot,
    save_json,
    sha,
)
from dmd_1x.pipeline.segment import normalize, prepare

_gpu = Lock()


# Match OpenCV in this study container. The horizontal pass accumulates
# sequentially. The vertical pass starts at the centre, then pairs equal
# weights going outwards. Both passes require single-round float32 FMA.
@triton.jit
def _horizontal(src, weights, dst, width: tl.constexpr, radius: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    base = (idx // width) * (width + 2 * radius) + idx % width
    acc = tl.full([block], 0.0, tl.float32)
    for i in tl.range(0, 2 * radius + 1, num_stages=2):
        acc = tl.fma(tl.load(src + base + i), tl.load(weights + i), acc)
    tl.store(dst + idx, acc)


@triton.jit
def _vertical(src, weights, dst, width: tl.constexpr, radius: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    base = idx + radius * width
    acc = tl.load(src + base) * tl.load(weights + radius)
    for i in tl.range(1, radius + 1, num_stages=2):
        pair = tl.load(src + base - i * width) + tl.load(src + base + i * width)
        acc = tl.fma(pair, tl.load(weights + radius + i), acc)
    tl.store(dst + idx, acc)


def _pad(arr, axis, radius):
    n = arr.shape[axis]
    ids = torch.arange(-radius, n + radius, device=arr.device) % (2 * n)
    ids = torch.where(ids >= n, 2 * n - 1 - ids, ids)
    return torch.index_select(arr, axis, ids).contiguous()


def illumination(raw, *, passes=False):
    radius = 1600
    block = 128
    src = torch.as_tensor(raw, device="cuda", dtype=torch.float32).contiguous()
    h, w = src.shape
    if w % block:
        raise ValueError("Invalid width")
    k = torch.as_tensor(cv.getGaussianKernel(2 * radius + 1, 400, cv.CV_32F).ravel(), device="cuda")
    grid = (h * w // block,)
    temp = torch.empty_like(src)
    dst = torch.empty_like(src)
    _horizontal[grid](_pad(src, 1, radius), k, temp, w, radius, block)
    _vertical[grid](_pad(temp, 0, radius), k, dst, w, radius, block)
    if passes:
        return temp.cpu().numpy(), dst.cpu().numpy()
    return dst.cpu().numpy()


def correct(raw):
    if raw.shape != (SIZE, SIZE) or raw.dtype != np.uint8:
        raise ValueError("Expected a native 4096² uint8 field")
    with _gpu:
        illum = illumination(raw)
    scale = np.median(illum[illum > 0]) if np.any(illum > 0) else np.median(illum)
    return normalize(raw.astype(np.float32) / (illum + 1e-6) * scale)


def check(row):
    d = baseline_folder(row)
    if json.loads((d / "input.json").read_text())["sha256"] != row["sha256"]:
        raise ValueError("Pilot input changed")
    native = tifffile.imread(d / "native.tif")
    expected = tifffile.imread(d / "corrected.tif")
    if not np.array_equal(expected, correct(native)):
        raise ValueError(f"GPU correction differs for pilot field {d.name}")
    return d.name


def fill(row):
    d = baseline_folder(row)
    if d.exists():
        return None
    # Stage outside the destination so inference can only see complete pairs.
    with tempfile.TemporaryDirectory(dir=BASELINE, prefix=".stage-") as tmp:
        staged = prepare(row, destination=Path(tmp) / "inputs", correct=correct)
        save_json(
            staged / "preprocessing.json",
            {
                "implementation": "prefill",
                "code": sha(Path(__file__)),
                "corrected_sha256": sha(staged / "corrected.tif"),
            },
        )
        if d.exists():
            return None
        try:
            staged.rename(d)
        except OSError:
            if d.is_dir():
                return None
            raise
    return d.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True, help="First missing field to prepare")
    args = parser.parse_args()
    cv.setNumThreads(1)
    rows, _ = inventory()
    references = pilot(rows)
    protocol = json.loads((INPUTS / "protocol.json").read_text())
    if (
        protocol["cv2"] != cv.__version__
        or protocol["gpu"] != torch.cuda.get_device_name()
        or protocol["torch"] != str(torch.__version__)
    ):
        raise RuntimeError("Pilot environment differs")
    with ThreadPoolExecutor(max_workers=8) as pool:
        verified = list(pool.map(check, references))
        print(f"Identical to all {len(verified)} CPU-corrected pilot images.", flush=True)
        completed = []
        todo = [r for r in rows if int(r["id"]) >= args.start]
        for field in pool.map(fill, todo):
            if field:
                completed.append(field)
                if len(completed) % 20 == 0:
                    print("Prepared", len(completed), "through", field, flush=True)
    print("New GPU corrections", len(completed), flush=True)


if __name__ == "__main__":
    main()
