"""Bind the 293 selected decisions to the December acquisition and original 2×/4× masks.

Compile once from the completed review. Subsequent segmentation needs only the
compact decision file, without any pre-filter masks or measurements on disk.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile

from .dataset import (
    HERE,
    INPUTS,
    SOURCE,
    TESTS,
    baseline_folder,
    inventory,
    inventory_matches,
    inventory_path,
    read_table,
    save_json,
    sha,
)

REVIEW = TESTS / "false_positive_screen/4-2"
PACK = INPUTS / "expanded_4-2.json"
SCREEN_SHA = "bfcafc16308b9f187e5cbf725222e813305f99962ffcd6427acf256b89f447d0"
PACK_SHA = "c9c3c02f02f8f9d566f98e8002788b3232d6ddc5562d70d4dd8a91284a4b8072"


def signature(maps, fused, objects, remove):
    """The same ID can describe another object when input, grouping or order changes."""
    h = hashlib.sha256()
    for a in (maps[2], maps[4], fused):
        h.update(np.asarray(a.shape, dtype="<u4").tobytes())
        h.update(np.ascontiguousarray(a, dtype="<u2"))
    members = [[i, sorted(objects[i]["members"])] for i in sorted(remove)]
    h.update(json.dumps(members, separators=(",", ":")).encode())
    return h.hexdigest()


def reviewed_inputs():
    """Hashes of the original images and scale masks for optional cache migration."""
    hashes = REVIEW / "field_hashes.csv"
    expected = json.loads((HERE / "triage_review_hashes.json").read_text())
    if sha(hashes) != expected[hashes.name]:
        raise ValueError("The reviewed input manifest changed")
    checks = {r["field_id"]: r for r in read_table(hashes)}
    # Field 66 had no primary profiles and hence no crops in the review manifest.
    checks["66"] = {
        "corrected.tif": "07ee036077c124d04e4f24d51a13b9e15d68cb86bb84f301a2679cf7bac2fea5",
        "labels_2.tif": "9de33945c32e915bf0f8fb33b44f4315884b33ac38a1ab343386769d70ad0f57",
        "labels_4.tif": "41385fd5848e43f03e953b03133ff77662b0fa30b0bd073a6c9ff7583b9e264f",
    }
    return checks


def compile_review():
    source = REVIEW / "screen.csv"
    if sha(source) != SCREEN_SHA:
        raise ValueError("The selected review inputs changed")
    rows = read_table(source)
    chosen = {}
    for r in rows:
        if r["expanded"] == "True":
            if r["v"] != "F" or r["a"] not in ("F", "M") or r["b"] not in ("F", "M"):
                raise ValueError("Invalid expanded decision")
            chosen.setdefault(r["field_id"], set()).add(int(r["Id"]))
    if sum(map(len, chosen.values())) != 293:
        raise ValueError("Incomplete expanded decision set")
    fields = {r["id"]: r for r in inventory()[0]}
    checks = reviewed_inputs()
    protocol = json.loads((INPUTS / "protocol.json").read_text())
    if not inventory_matches(sha(inventory_path(SOURCE)), protocol["inventory"]):
        raise ValueError("Unrecognized December inventory")

    def make(fid):
        d = baseline_folder(fields[fid])
        for name, value in checks[fid].items():
            if name != "field_id" and sha(d / name) != value:
                raise ValueError(f"Changed review inputs for {fid}: {name}")
        if json.loads((d / "input.json").read_text())["sha256"] != fields[fid]["sha256"]:
            raise ValueError(f"Unexpected image for {fid}")
        maps = {s: tifffile.imread(d / f"labels_{s}.tif") for s in (2, 4)}
        fused = tifffile.imread(d / "labels_4-2.tif")
        objects = {
            int(k): v
            for k, v in json.loads((d / "lineage_4-2.json").read_text())["objects"].items()
        }
        ids = sorted(chosen[fid])
        return fid, {"ids": ids, "signature": signature(maps, fused, objects, ids)}

    with ThreadPoolExecutor(8) as pool:
        selected = dict(pool.map(make, sorted(chosen, key=int)))
    meta = json.loads((REVIEW / "review_run.json").read_text())
    if meta["screen"] != SCREEN_SHA:
        raise ValueError("Review run and decisions do not agree")
    pack = {
        "mode": "expanded",
        "removed": 293,
        "run": meta["version"],
        "screen_sha256": SCREEN_SHA,
        "inventory": protocol["inventory"],
        "protocol": sha(INPUTS / "protocol.json"),
        "fields": selected,
    }
    if PACK.exists() and json.loads(PACK.read_text()) != pack:
        raise ValueError("Refusing to overwrite a different review")
    save_json(PACK, pack)
    print(PACK, sha(PACK), len(selected), flush=True)


def load_review(inputs=None):
    source = SOURCE if inputs is None else inputs
    directory = INPUTS if inputs is None else inputs
    path = PACK if inputs is None else inputs / PACK.name
    if sha(path) != PACK_SHA:
        raise ValueError("Changed expanded review file. Check the original approved selection.")
    pack = json.loads(path.read_text())
    protocol = directory / "protocol.json"
    if (
        not inventory_matches(sha(inventory_path(source)), pack["inventory"])
        or pack["protocol"] != sha(protocol)
        or sha(source / "overlaps.tsv") != json.loads(protocol.read_text())["overlaps"]
    ):
        raise ValueError("Wrong acquisition or segmentation protocol for the expanded review")
    return pack


def excluded(pack):
    return {(int(fid), i) for fid, item in pack["fields"].items() for i in item["ids"]}


if __name__ == "__main__":
    compile_review()
