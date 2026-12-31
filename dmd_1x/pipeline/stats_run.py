"""Shared runtime budget, input verification and restartable sampling."""
from __future__ import annotations

import fcntl
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager


def budget():
    """Confine children to at most 30 CPUs and leave two logical CPUs for other work."""
    allowed = sorted(os.sched_getaffinity(0))
    n = min(30, max(1, len(allowed) - 2))
    if n < 4:
        raise RuntimeError("The study requires at least four available CPUs for sampling")
    os.sched_setaffinity(0, allowed[:n])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    return n


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


@contextmanager
def lock():
    from .stats_fit import ROOT
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "run.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        yield


def preflight():
    from .dataset import MEASUREMENTS, RESULTS, save_json
    from .stats_data import jobs
    from .stats_fit import ROOT, fingerprint, frame
    from .validate_full import validate
    report = validate(RESULTS, "4-2", folder=MEASUREMENTS)
    for view in ("primary", "pooled"):
        count = len(frame("instance", view))
        if count != report["views"][view]["count"] or len(frame("image_summary", view)) != report["fields"]:
            raise ValueError(f"Incorrect cohort in {view}")
    tasks, source = jobs(), fingerprint()
    if not all(j["chains"] == 4 for j in tasks):
        raise ValueError("Unexpected chain count")
    manifest = dict(source=source, cohort=report, jobs=tasks)
    save_json(ROOT / "manifest.json", manifest)
    log("Verified", report["fields"], "fields,", count, "profiles,", len(tasks), "jobs",
        "CPUs", sorted(os.sched_getaffinity(0)))
    return tasks, source


def sample(tasks, source, n, on_complete=None):
    from .stats_fit import run_job, checkpoint, fingerprint
    if fingerprint() != source:
        raise RuntimeError("Input or model changed after preflight")
    pending = [j for j in tasks if not checkpoint(j, source, verify=True)]
    if not pending:
        log("All", len(tasks), "verified fits available")
        return
    workers = min(7, n // 4, len(pending))
    log("Starting", len(pending), "fits with", workers, "workers")
    failures = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        running = {pool.submit(run_job, job, source): job for job in pending}
        for i, future in enumerate(as_completed(running), 1):
            job = running[future]
            try:
                status = future.result()
                row = checkpoint(job, source)
                if row is None:
                    raise RuntimeError("Missing or incomplete checkpoint")
                log(i, "/", len(pending), job["id"], status, row["warning_message"],
                    round(row["wall_seconds_total"], 1), "s")
            except Exception as exc:
                log("FAILED", job["id"], repr(exc))
                failures.append(job["id"])
                continue
            if on_complete is not None:
                on_complete(job, row)
    if failures:
        raise RuntimeError(f"See sampling.log for {failures}")
    if fingerprint() != source:
        raise RuntimeError("Cohort or model changed during fitting")


def check_warnings(tasks, source, n, reports_only=False, *, report_name="pilot_replication.json"):
    """Replicate flagged fits without selecting estimates by outcome."""
    from .stats_fit import ROOT, checkpoint
    from .stats_reports import reported
    from .dataset import save_json

    flagged = []
    for job in tasks:
        row = reported(checkpoint(job, source))
        if row and row["engine_fit_status"] == "warn":
            flagged.append((row, dict(job, seed=job["seed"] + 100000)))
    if not flagged:
        save_json(ROOT / report_name, [])
        return
    if not reports_only:
        log("Checking flagged fits with independent seeds", len(flagged))
        sample([j for _, j in flagged], source, n)
    review = []
    for original, repeat in flagged:
        replica = reported(checkpoint(repeat, source, verify=True))
        if not replica:
            raise RuntimeError(f"Missing diagnostic replication for {repeat['id']}")
        record = dict(id=repeat["id"], original_seed=original["seed"], check_seed=repeat["seed"],
                      original_warning=original["warning_message"], check_warning=replica["warning_message"],
                      original_divergences=original["divergences"], check_divergences=replica["divergences"],
                      check_trace=replica["trace_path"])
        keys = ["delta_mean", "delta_median"]
        if "delta_expected" in original:
            keys.append("delta_expected")
        for key in keys:
            record[key] = dict(original=original[key], check=replica[key],
                               original_hdi=[original[key + "_hdi_low"], original[key + "_hdi_high"]],
                               check_hdi=[replica[key + "_hdi_low"], replica[key + "_hdi_high"]],
                               original_pd=original[key + "_pd"], check_pd=replica[key + "_pd"],
                               check_in_original_hdi=original[key + "_hdi_low"] <= replica[key] <= original[key + "_hdi_high"],
                               original_in_check_hdi=replica[key + "_hdi_low"] <= original[key] <= replica[key + "_hdi_high"])
        review.append(record)
    save_json(ROOT / report_name, review)
    for record in review:
        if not all(record[key][flag] for key in record if key.startswith("delta_")
                   for flag in ("check_in_original_hdi", "original_in_check_hdi")):
            raise RuntimeError(f"Unstable estimate: {record['id']}")


def remaining(tasks, source, n):
    """Keep samplers busy while up to two CPU slots prepare finished figures."""
    from .stats_fit import ROOT, checkpoint
    from .stats_reports import render, render_version, export_tables, reported
    from .dataset import save_json

    def priority(j):
        # Finish manuscript fields first, then schedule the larger pooled
        # profile fits ahead of smaller fits to avoid trailing idle workers.
        return (j["level"] == "instance", j["view"] == "primary", -j["draws"])

    pending = sorted(tasks[20:], key=priority)
    fits = {j["id"]: reported(checkpoint(j, source, verify=True)) for j in tasks}
    field_jobs = [j for j in tasks if j["level"] == "image_summary"]
    field_exported = False
    rendering = {}
    version = render_version()

    def done(job, row):
        nonlocal field_exported
        row = reported(row)
        fits[job["id"]] = row
        rendering[pool.submit(render, [job], [row], version, False)] = job["id"]
        if not field_exported and all(fits[j["id"]] for j in field_jobs):
            field_rows = [fits[j["id"]] for j in field_jobs]
            export_tables(field_jobs, field_rows, ROOT / "image_tables", False)
            field_exported = True
            log("All six manuscript tables are available")
        status = {k: v["fit_status"] for k, v in fits.items() if v}
        save_json(ROOT / "progress.json", dict(completed=len(status), total=len(tasks),
                  disk_free_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2), status=status))

    with ProcessPoolExecutor(min(n, 2), mp_context=multiprocessing.get_context("spawn")) as pool:
        sample(pending, source, n, done)
        for future, name in rendering.items():
            if future.exception() is not None:
                log("Rendering will be retried at final export", name, future.exception())


def needs_replication(row):
    """Reserve independent checks for mixing flags and frequent divergences."""
    return (row["divergences"] >= 0.001 * row["draws"] * row["chains"]
            or row["rhat_max"] > 1.01
            or min(row["ess_bulk_min"], row["ess_tail_min"]) < 400
            or "_mixing" in row["engine_warning_message"])


def additional_checks(tasks, source, n, reports_only):
    from .stats_fit import checkpoint
    from .stats_reports import reported
    selected = {"image_summary": [], "instance": []}
    for job in tasks[20:]:
        row = reported(checkpoint(job, source, verify=True))
        if not row:
            raise RuntimeError(f"Missing original fit for {job['id']}")
        if needs_replication(row):
            selected[job["level"]].append(job)
    for level, name in (("image_summary", "field"), ("instance", "profile")):
        check_warnings(selected[level], source, n, reports_only, report_name=f"{name}_replication.json")


def main(*, preview=False, reports_only=False, check_flagged=False):
    n = budget()
    from .dataset import save_json
    from .stats_fit import ROOT, PLOTS
    from .stats_reports import publish, write_inputs

    with lock():
        tasks, source = preflight()
        write_inputs()
        if not reports_only:
            sample(tasks[:20], source, n)
        check_warnings(tasks[:20], source, n, reports_only)
        publish(tasks[:20], source, n, preview=True)
        log("First batch complete. Diagnostic warnings retained on affected estimates.")
        if preview:
            return
        if not reports_only:
            remaining(tasks, source, n)
        if check_flagged:
            additional_checks(tasks, source, n, reports_only)
        from dmd_1x.visualizations.stats_overlays import run
        run(PLOTS / "overlay_qc")
        publish(tasks, source, n, preview=False)
        save_json(ROOT / "progress.json", dict(completed=len(tasks), total=len(tasks),
                  index=str(PLOTS / "index.html"), finished=True))
        log("DMD statistical exports complete")


if __name__ == "__main__":
    main()
