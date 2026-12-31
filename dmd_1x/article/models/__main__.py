"""Fit or replay the seven fully paired article models."""

import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import pandas as pd

    from .design import CONDITIONS, MODELS, RATS, build, read_tables
    from .posterior import derive
    from .predictive import predict
    from .sample import check_gradient, diagnostics, digest, fit, load_chain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements",
        type=Path,
        required=True,
        help="Directory containing corrected fields.csv and measurements_cleaned.csv",
    )
    parser.add_argument("--out", type=Path, help="New directory for outputs")
    parser.add_argument("--chains", type=Path, help="Replay saved full chains instead of fitting")
    parser.add_argument("--metric", choices=MODELS, help="Select one outcome instead of all seven")
    parser.add_argument(
        "--check", action="store_true", help="Check the inputs and gradients without fitting"
    )
    args = parser.parse_args()
    if not args.check and args.out is None:
        parser.error("--out is required for a fit or replay")
    if args.out is not None and (args.out.exists() or args.out.is_symlink()):
        parser.error("--out must be a new directory")
    metrics = [args.metric] if args.metric else list(MODELS)
    files = ("fields.csv", "measurements_cleaned.csv")
    source = {name: digest(args.measurements / name) for name in files}
    fields, profiles = read_tables(args.measurements)
    designs = {}
    checks = {}
    for metric in metrics:
        design = build(MODELS[metric], fields, profiles)
        error = check_gradient(design)
        checks[metric] = {
            "design": design.key,
            "parameters": len(design.q),
            "max_gradient_error": error,
            "observations": len(design.y),
        }
        designs[metric] = design
        if args.check and args.chains:
            load_chain(args.chains, metric, design)
        print(f"{metric}: {len(design.y)} observations, gradient error {error:.2g}", flush=True)
    if any(digest(args.measurements / name) != checksum for name, checksum in source.items()):
        raise RuntimeError("The measurement tables changed during preparation")
    report = {"inputs": source, "checks": checks}
    if args.out is not None:
        args.out.mkdir(parents=True)
        (args.out / "design.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.check:
        return

    chains = args.chains or args.out / "chains"
    if not args.chains:
        chains.mkdir()
    folder = args.out / "draws"
    folder.mkdir()
    results, predictive = [], []
    for metric, design in designs.items():
        print(f"{metric}: {'replaying' if args.chains else 'sampling'} four chains", flush=True)
        if not args.chains:
            fit(design, chains / f"{metric}.npz")
        theta, stats, path, sha = load_chain(chains, metric, design)
        rats, sample = derive(theta, design)
        row = diagnostics(metric, design, theta, stats, path, sha, sample)
        np.savez_compressed(
            folder / f"{metric}.npz",
            rats=rats,
            sample=sample,
            rat_names=RATS,
            condition=CONDITIONS,
            chain_file=path,
        )
        checks = list(predict(metric, design, theta))
        for key, extra in (("", False), ("extra_", True)):
            subset = [c for c in checks if c["extra"] == extra]
            row[key + "checks"] = len(subset)
            row[key + "missed"] = sum(c["adopted_flag"] for c in subset)
        results.append(row)
        predictive.extend(checks)
        pd.DataFrame(results).to_csv(args.out / "diagnostics.csv", index=False)
        pd.DataFrame(predictive).to_csv(args.out / "predictive.csv", index=False)
        print(
            f"{metric}: R-hat max {row['rhat_max']:.4f}, {row['missed']} core and "
            f"{row['extra_missed']} additional predictive misses",
            flush=True,
        )
        del theta, stats
    warnings = [r["metric"] for r in results if r["flag"]]
    if warnings:
        raise SystemExit("Review sampler diagnostics before reporting " + ", ".join(warnings))


if __name__ == "__main__":
    main()
