#!/usr/bin/env python3
"""Process the complete DY MC dataset in bounded CRAB tasks with overlapping job tails."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess

from CRABAPI.RawCommand import crabCommand
from submit_data_sequential import wait_for_completion


DATASET = "/DYto2L-2Jets_MLL-50_TuneCP5_5p36TeV_amcatnloFXFX-pythia8/HINPbPbSpring23MiniAOD-132X_mcRun3_2023_realistic_HI_v9-v3/MINIAODSIM"
REQUEST = "PbPb23_MC_DYto2L2Jets_v2_full"
MANIFEST = Path(".dy_mc_full_manifest.json")
DEFAULT_FILES_PER_TASK = 100


def project_path(part):
    return Path("crab_{}_part{:03d}".format(REQUEST, part))


def validate_manifest(manifest):
    files = manifest["files"]
    size = manifest["files_per_task"]
    if (manifest["dataset"] != DATASET or type(size) is not int or size <= 0
            or not isinstance(files, list) or not files
            or not all(isinstance(f, str) and f.startswith("/store/") and f.endswith(".root")
                       for f in files)
            or files != sorted(set(files))):
        raise RuntimeError("Invalid DY manifest; do not modify an existing campaign's file list")


def load_or_create_manifest(files_per_task):
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        validate_manifest(manifest)
        if files_per_task is not None and files_per_task != manifest["files_per_task"]:
            raise RuntimeError("Cannot change partition size for an existing campaign")
        return manifest

    if list(Path(".").glob("crab_{}_part*".format(REQUEST))):
        raise RuntimeError("Existing partition tasks but no manifest; restore the original manifest")

    output = subprocess.check_output(
        ["dasgoclient", "-query", "file dataset={} | grep file.name".format(DATASET),
         "-limit", "0"], universal_newlines=True)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    manifest = {
        "dataset": DATASET,
        "files_per_task": files_per_task or DEFAULT_FILES_PER_TASK,
        "files": sorted(set(lines)),
    }
    validate_manifest(manifest)
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(MANIFEST)
    return manifest


def partition_sizes(manifest):
    size = manifest["files_per_task"]
    return [len(manifest["files"][start:start + size])
            for start in range(0, len(manifest["files"]), size)]


def report_failures(failures):
    print("Failed jobs by partition:", flush=True)
    for part, failed in failures.items():
        print("  part{:03d}: {}".format(part, ",".join(sorted(failed, key=int)) or "none"),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files-per-task", type=int,
                        help="Maximum input files per task (default: 100 for a new campaign)")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Save or inspect the partition manifest without submitting jobs")
    parser.add_argument("--first-part", type=int, default=0,
                        help="First partition index, inclusive (default: 0)")
    parser.add_argument("--last-part", type=int,
                        help="Last partition index, inclusive (default: final partition)")
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument("--retry-rounds", type=int, default=1,
                        help="Deferred retry rounds per invocation (0 disables)")
    parser.add_argument("--transfer-tail-percent", type=int, default=10,
                        help="Maximum percentage of jobs still running or transferring before submitting the next partition "
                             "(default: 10; 0 disables overlap)")
    args = parser.parse_args()
    if args.first_part < 0 or (args.last_part is not None and args.last_part < args.first_part):
        parser.error("Require 0 <= first-part <= last-part")
    if args.files_per_task is not None and args.files_per_task <= 0:
        parser.error("--files-per-task must be positive")
    if args.poll_seconds <= 0 or args.retry_rounds < 0:
        parser.error("--poll-seconds must be positive and --retry-rounds nonnegative")

    if not 0 <= args.transfer_tail_percent <= 100:
        parser.error("--transfer-tail-percent must be between 0 and 100")

    os.chdir(str(Path(__file__).resolve().parent))
    with open(".crab_dy_sequence.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if Path("crab_" + REQUEST).exists():
            raise RuntimeError("Unpartitioned full-production task already exists; investigate overlap")
        manifest = load_or_create_manifest(args.files_per_task)
        sizes = partition_sizes(manifest)
        last_part = len(sizes) - 1 if args.last_part is None else args.last_part
        if not 0 <= args.first_part <= last_part < len(sizes):
            parser.error("Partition range must lie within 0..{}".format(len(sizes) - 1))
        print("{} input files across {} tasks (up to {} files per task)".format(
            len(manifest["files"]), len(sizes), manifest["files_per_task"]), flush=True)
        for part, size in enumerate(sizes):
            print("  part{:03d}: {} files".format(part, size), flush=True)
        if args.prepare_only:
            return

        print("Processing partitions {:03d} through {:03d} (inclusive)".format(
            args.first_part, last_part), flush=True)
        failures = {}
        # Release each successor at the active-job threshold; older tails may
        # drain concurrently. Collect all terminal results before retrying.
        draining_parts = []
        for part in range(args.first_part, last_part + 1):
            size = sizes[part]
            project = project_path(part)
            if not project.exists():
                # Do not silently recreate missing projects in the middle of a campaign.
                if any(project_path(i).exists() for i in range(part + 1, len(sizes))):
                    raise RuntimeError("Missing earlier CRAB project: {}".format(project))
                env = dict(os.environ, DY_MC_MANIFEST=str(MANIFEST.resolve()),
                           DY_MC_PARTITION=str(part))
                subprocess.check_call(
                    ["crab", "submit", "-c", "crab_mc_leptons_DYto2L2Jets.py"], env=env)
                if not project.is_dir():
                    raise RuntimeError("Missing CRAB project: {}".format(project))
            else:
                print("Monitoring existing task {}".format(project), flush=True)
            tail_percent = (args.transfer_tail_percent
                            if part < last_part else 0)
            failed = wait_for_completion(
                project, args.poll_seconds, transfer_tail_percent=tail_percent,
                expected_jobs=size)
            if failed is None:
                draining_parts.append(part)
            else:
                failures[part] = failed

        # All requested tasks have now been submitted. No early release here.
        for part in draining_parts:
            failures[part] = wait_for_completion(
                project_path(part), args.poll_seconds, expected_jobs=sizes[part])

        # Retain ascending partition order for the deferred retry phase.
        failures = dict(sorted(failures.items()))
        report_failures(failures)
        for round_number in range(1, args.retry_rounds + 1):
            if not any(failures.values()):
                break
            print("Deferred retry round {}".format(round_number), flush=True)
            for part, failed in failures.items():
                if not failed:
                    continue
                project = project_path(part)
                failed = wait_for_completion(
                    project, args.poll_seconds, expected_jobs=sizes[part])
                if not failed:
                    failures[part] = {}
                    continue
                jobids = ",".join(sorted(failed, key=int))
                print("Resubmitting part{:03d} jobs {}".format(part, jobids), flush=True)
                result = crabCommand("resubmit", dir=str(project), jobids=jobids)
                if result.get("commandStatus", result.get("status")) != "SUCCESS":
                    raise RuntimeError("Resubmission not accepted: {}".format(project))
                failures[part] = wait_for_completion(
                    project, args.poll_seconds, previous=failed, expected_jobs=sizes[part])
            report_failures(failures)

        if any(failures.values()):
            raise SystemExit("Some jobs remain failed; inspect the summary before restarting.")
        print("All requested DY MC partitions completed successfully.", flush=True)


if __name__ == "__main__":
    main()
