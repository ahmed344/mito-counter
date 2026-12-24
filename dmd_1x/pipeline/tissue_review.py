"""Optional, explicitly endorsed replacements for the automatic fibre mask."""

import hashlib
import io
import json

import cv2
import numpy as np
import tifffile


def reviewed_mask(folder, row, tissue, info):
    """Validate a reviewed mask and its sidecar before replacing either output."""
    meta = folder / "reviewed_tissue.json"
    files = [p for p in folder.glob("reviewed_tissue.*") if p != meta]
    if not files and not meta.exists():
        return tissue, info
    if (
        len(files) != 1
        or files[0].suffix not in {".png", ".tif", ".tiff"}
        or not meta.is_file()
        or not files[0].is_file()
    ):
        raise ValueError(f"{folder}: expected reviewed_tissue.json and one binary PNG or TIFF")
    path = files[0]
    metadata = meta.read_bytes()
    review = json.loads(metadata)
    if (
        not isinstance(review, dict)
        or review.get("reviewed") is not True
        or any(
            not isinstance(review.get(k), str) or not review[k].strip()
            for k in ("reviewer", "reason")
        )
    ):
        raise ValueError(f"{meta}: explicit review, reviewer and reason are required")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if review.get("dm3_sha256") != row["sha256"] or review.get("mask_sha256") != digest:
        raise ValueError(f"{meta}: DM3 or reviewed mask hash mismatch")
    if path.suffix == ".png":
        if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"{path}: invalid PNG")
        mask = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        with tifffile.TiffFile(io.BytesIO(payload)) as tf:
            if len(tf.pages) != 1:
                raise ValueError(f"{path}: expected one TIFF plane")
            mask = tf.pages[0].asarray()
    if (
        mask is None
        or mask.shape != tissue.shape
        or mask.dtype.kind not in "bui"
        or not (np.all(mask <= 1) or np.all((mask == 0) | (mask == 255)))
    ):
        raise ValueError(f"{path}: expected a native full-field binary mask (0/1 or 0/255)")
    corrected = mask != 0
    # Keep the automatic measurements separate so they cannot be mistaken
    # for descriptions of the replacement mask.
    return corrected, {
        "reviewed": True,
        "reviewer": review["reviewer"].strip(),
        "reason": review["reason"].strip(),
        "dm3_sha256": row["sha256"],
        "mask_sha256": digest,
        "mask_file": path.name,
        "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
        "automatic_qc": info,
        "changed_pixels": int(np.count_nonzero(tissue != corrected)),
        "excluded_fraction": 1.0 - float(corrected.mean()),
        "needs_review": False,
        "flags": [],
    }
