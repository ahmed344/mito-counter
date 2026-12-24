"""Reproduce the DMD TEM paper using its verified preprocessing and fit settings."""

import argparse
from collections.abc import Iterable
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

import yaml

from dmd_1x.paper_tables import FIT_SUMMARIES, export_tables


STUDY_DIR = Path(__file__).resolve().parent
IMAGE_SUMMARIES = (
    "measurements_cleaned_ss_summary.csv",
    "measurements_cleaned_imf_summary.csv",
    "measurements_cleaned_no_compartment_summary.csv",
)
MODEL_NAME = "MitoNet_v1.pth"
MODEL_SHA256 = "487d63dd1deb971a3e374785b350673ee5427e0ffcd44880bf9a54f6c2c4bf04"
MODEL_URL = f"https://zenodo.org/records/6861565/files/{MODEL_NAME}"


def check_weights(path: Path) -> None:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError(f"Unexpected SHA-256 for {path}. Use the full pretrained MitoNet v1 from {MODEL_URL}.")


def study_weights(output: Path) -> Path:
    local_model = STUDY_DIR.parent / "models" / MODEL_NAME
    cached_model = output / "models" / MODEL_NAME
    for candidate in (local_model, cached_model):
        if candidate.is_file():
            check_weights(candidate)
            return candidate

    cached_model.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_NAME} from Zenodo", flush=True)
    with TemporaryDirectory(dir=cached_model.parent) as staging:
        download = Path(staging) / MODEL_NAME
        with urlopen(MODEL_URL, timeout=90) as response, download.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        check_weights(download)
        download.replace(cached_model)
    return cached_model


def process_sample(raw: Path, output: Path) -> None:
    import numpy as np
    from skimage.exposure import rescale_intensity
    import tifffile

    import mitonet_infenence
    from dmd_1x import build_measurements_csv, dm3_to_tiff
    from dmd_1x.visualizations import build_segmentation_overlay_qc
    from tiff_background_correct import shading_correct_flatfield

    # RAW/<muscle_genotype>/<compartment_animal>/<image>.dm3 encodes the study labels.
    processed = output / "Processed"
    weights = study_weights(output)
    image_path, metadata = dm3_to_tiff.export_dm3(str(raw), str(processed), str(raw.parents[2]))
    image = Path(image_path)

    # The paper stretched the floating-point flat field before truncating to uint8.
    corrected, _, _ = shading_correct_flatfield(
        tifffile.imread(image), sigma=400, eps=1e-6, background_downsample_factor=1,
    )
    bounds = tuple(np.percentile(corrected, (1, 99.8)))
    corrected_image = image.with_name(f"{image.stem}_corrected.tif")
    pixels = rescale_intensity(corrected, in_range=bounds, out_range=(0, 255)).astype(np.uint8)
    tifffile.imwrite(corrected_image, pixels, photometric="minisblack")

    mitonet_infenence.main(STUDY_DIR / "mitonet_study.yaml", input_image=corrected_image, weights=weights)
    # Archived QC overlays show the segmentation on the original converted TIFF.
    overlay = build_segmentation_overlay_qc.build_overlay_input(image, processed, output / "results" / "overlay_qc")
    build_segmentation_overlay_qc.process_one_overlay(overlay)
    build_measurements_csv.main(Path(metadata), output / "results")


def require_files(directory: Path, filenames: Iterable[str]) -> None:
    missing = [name for name in filenames if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing study inputs in {directory}: {', '.join(missing)}")


def reproduce_results(inputs: Path, output: Path, fits: Path) -> None:
    require_files(inputs, IMAGE_SUMMARIES)
    require_files(fits, FIT_SUMMARIES.values())
    from dmd_1x.visualizations import metric_stats, metric_stats_no_compartment

    export_tables(fits, output / "paper_tables")
    print("Drawing genotype and muscle contrasts within SS and IMF", flush=True)
    ss, imf, pooled_csv = (inputs / name for name in IMAGE_SUMMARIES)
    by_compartment = metric_stats.load_image_summary_dataframe([ss, imf])
    metric_stats.generate_image_summary_outputs(
        by_compartment,
        figure_dir=output / "figures_image_summary",
        genotype_summary_csv=fits / FIT_SUMMARIES["genotype"],
        muscle_summary_csv=fits / FIT_SUMMARIES["muscle"],
        paper_plots_only=True,
    )
    print("Drawing pooled muscle contrasts", flush=True)
    pooled = metric_stats_no_compartment.load_single_dataframe(pooled_csv)
    metric_stats_no_compartment.generate_image_summary_outputs(
        pooled,
        units=metric_stats_no_compartment.metric_units(),
        figure_dir=output / "figures_image_summary_no_compartment",
        muscle_summary_csv=fits / FIT_SUMMARIES["pooled"],
        paper_plots_only=True,
    )


def refit(inputs: Path, output: Path) -> None:
    require_files(inputs, IMAGE_SUMMARIES)
    for spec, fitter in (
        ("hierarchical_bayes_image_summary_config.yaml", "hierarchical_bayes_metrics.py"),
        ("hierarchical_bayes_muscle_image_summary_config.yaml", "hierarchical_bayes_muscle_metrics.py"),
        ("hierarchical_bayes_muscle_no_compartment_image_summary_config.yaml", "hierarchical_bayes_muscle_metrics.py"),
    ):
        config = yaml.safe_load((STUDY_DIR / spec).read_text())
        paths = config["paths"]
        if "input_csvs" in paths:
            paths["input_csvs"] = [str(inputs / Path(path).name) for path in paths["input_csvs"]]
        else:
            paths["input_csv"] = str(inputs / Path(paths["input_csv"]).name)
        for key in ("summary_csv", "trace_dir", "figure_root"):
            paths[key] = str(output / Path(paths[key]).name)
        # The working configurations also support selective reruns. A study refit
        # uses every contrast in the order specified by the study configurations.
        fit_settings = config["fits"] if "fits" in config else config["fit_grid"]["metrics"]
        for fit in fit_settings.values():
            fit["repeat"] = True
        config["runtime"]["summary_update_mode"] = "replace"
        with NamedTemporaryFile(mode="w", suffix=".yaml") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
            handle.flush()
            subprocess.run([sys.executable, str(STUDY_DIR / fitter), "--config", handle.name], check=True)
    export_tables(output, output / "paper_tables")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sample = sub.add_parser("sample", help="Process one raw DM3 micrograph.")
    sample.add_argument("input", type=Path)
    results = sub.add_parser("results", help="Reproduce the six study tables and source plots.")
    results.add_argument("input", type=Path)
    results.add_argument("--fits", type=Path, help="Read posterior summaries from a separate refit directory.")
    fit = sub.add_parser("refit", help="Resample the three sets of image-summary models.")
    fit.add_argument("input", type=Path)
    for command in (sample, results, fit):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs, output = args.input.resolve(), args.output.resolve()
    if args.action == "sample":
        if inputs.suffix.lower() != ".dm3" or not inputs.is_file() or len(inputs.parents) < 3:
            parser.error("sample requires a DM3 inside <muscle_genotype>/<compartment_animal>/")
    elif not inputs.is_dir():
        parser.error(f"Input directory does not exist: {inputs}")
    fits = (getattr(args, "fits", None) or inputs).resolve()
    if any(output == source or output in source.parents for source in (inputs, fits)):
        parser.error("Choose a separate output directory to preserve the inputs.")
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.action == "sample":
            process_sample(inputs, output)
        elif args.action == "results":
            reproduce_results(inputs, output, fits)
        else:
            refit(inputs, output)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{args.action}: {error}\n")


if __name__ == "__main__":
    main()
