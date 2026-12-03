#!/usr/bin/env python3
"""Generate ROOT file lists from CRAB outputs on the Trieste EOS."""

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

EOS = "root://eosinfnts.ts.infn.it:1094"
BASE = "/eos/infnts/cms/store/user/ecoradin/ZJet"


def ls(path, recursive=False):
    command = ["xrdfs", EOS, "ls"]
    if recursive:
        command.append("-R")
    command.append(str(path))
    output = subprocess.check_output(command, universal_newlines=True)
    return [PurePosixPath(line.strip()) for line in output.splitlines()
            if line.strip()]


def resolve_dataset(selector, primary_dirs):
    # Accept a primary dataset, an exact CRAB output tag, or primary/tag.
    # An optional @timestamp selects a specific CRAB submission.
    name, sep, timestamp = selector.partition("@")
    parts = name.split("/")
    if len(parts) == 2:
        primary, tag = parts
        candidates = [p for p in primary_dirs if p.name == primary]
    elif len(parts) == 1:
        primary = None
        tag = name
        candidates = [p for p in primary_dirs if p.name == name]
    else:
        raise ValueError("Use DATASET, CRAB_TAG or DATASET/CRAB_TAG")

    if primary is not None:
        tasks = [t for p in candidates for t in ls(p) if t.name == tag]
    elif candidates:
        tasks = [t for p in candidates for t in ls(p)]
    else:
        tasks = [t for p in primary_dirs for t in ls(p) if t.name == tag]

    if len(tasks) != 1:
        choices = "\n".join("  " + str(t) for t in tasks)
        raise ValueError("{}: expected one CRAB output tag, found {}{}".format(
            selector, len(tasks), "\n" + choices if choices else ""))

    submissions = [p for p in ls(tasks[0])
                   if re.fullmatch(r"\d{6}_\d{6}", p.name)]
    if sep:
        submissions = [p for p in submissions if p.name == timestamp]
    if len(submissions) != 1:
        choices = "\n".join("  " + name + "@" + p.name for p in submissions)
        raise ValueError("{}: expected one submission, found {}{}".format(
            selector, len(submissions), "\n" + choices if choices else ""))
    return submissions[0]


def collect_files(submission):
    output_dirs = sorted(
        p for p in ls(submission)
        if re.fullmatch(r"\d{4}", p.name)
    )

    if not output_dirs:
        raise ValueError(
            "No numbered output directories found in "
            + str(submission)
        )

    files = set()

    for directory in output_dirs:
        root_files = [
            p for p in ls(directory)
            if p.suffix == ".root"
        ]

        print("  {}: {} ROOT files".format(
            directory.name, len(root_files)))

        files.update(
            EOS.rstrip("/") + "/" + str(p)
            for p in root_files
        )

    return sorted(files)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+",
                        help="Primary dataset or exact CRAB output tag; "
                             "use primary/tag or tag@timestamp to disambiguate")
    parser.add_argument("-o", "--output", type=Path,
                        help="Output list (default: samples_<dataset>.txt)")
    args = parser.parse_args()
    if len(args.datasets) > 1 and args.output is None:
        parser.error("Specify --output when combining datasets")
    output = args.output or Path("samples_" + args.datasets[0].replace("/", "_").replace("@", "_") + ".txt")

    try:
        primary_dirs = ls(BASE)
        files = set()
        for selector in args.datasets:
            submission = resolve_dataset(selector, primary_dirs)
            sample_files = collect_files(submission)
            if not sample_files:
                raise ValueError("No ROOT files found in " + str(submission))
            print("{}: {} ROOT files\n  {}".format(selector, len(sample_files), submission))
            files.update(sample_files)
        # Do not replace an existing list if any input discovery failed.
        output.write_text("\n".join(sorted(files)) + "\n")
        print("Saved {} unique ROOT files to {}".format(len(files), output))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
