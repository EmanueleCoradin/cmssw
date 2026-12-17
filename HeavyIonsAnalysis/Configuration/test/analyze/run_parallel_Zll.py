#!/usr/bin/env python3
"""Run independent Zll ROOT analyses, hadd them, and finalize their output.

Run from HeavyIonsAnalysis/Configuration/test/analyze in the configured
CMSSW environment. Place finalize_parallel_Zll.py alongside this wrapper.
Every run retains its lists, logs, shard outputs and raw hadd output.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

MACRO = "analyze_HI_TTreeReader_Zll.C"
SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+\Z")
EVENT_COUNT = re.compile(r"^\[Profile\] Events processed:\s*(\d+)\s*$", re.M)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_input_list(path):
    return [line for line in Path(path).read_text().splitlines() if line]


def partition(files, count):
    """Disjoint contiguous groups differing in size by at most one file."""
    count = min(count, len(files))
    size, remainder = divmod(len(files), count)
    start = 0
    for i in range(count):
        end = start + size + (i < remainder)
        yield files[start:end]
        start = end


def root_call(args, sample_name, input_list):
    # Pass all analyzer arguments explicitly. subprocess is used without a shell.
    values = [args.collision, sample_name, args.lepton, str(input_list),
              args.corrected_electrons, args.weight_file, not args.no_trigger,
              args.centrality_only, args.study_jet_matching,
              args.weight_file_cen0_30, args.weight_file_cen30_80]
    encoded = [str(x).lower() if isinstance(x, bool) else
               json.dumps(x, ensure_ascii=False) for x in values]
    return ["root", "-l", "-b", "-q", MACRO + "(" + ",".join(encoded) + ")"]


def run_logged(command, log, env=None):
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                env=env, stdin=subprocess.DEVNULL)
    require(result.returncode == 0,
            f"Command failed (exit {result.returncode}); see {log}")


@dataclass
class Shard:
    index: int
    sample: str
    input_list: Path
    log: Path
    output: Path = None
    suffix: str = ""
    events: int = 0


def run_shard(args, shard, run_dir, env):
    run_logged(root_call(args, shard.sample, shard.input_list), shard.log, env)
    log_text = shard.log.read_text(errors="replace")
    matches = EVENT_COUNT.findall(log_text)
    require("[Timing] Total analysis:" in log_text and len(matches) == 1,
            f"Incomplete or unexpected analyzer log: {shard.log}")
    shard.events = int(matches[0])
    require(shard.events > 0, f"No processed events: {shard.log}")

    # Discover the actual filename instead of duplicating the weight suffix logic.
    correction = "corrected" if args.corrected_electrons else "uncorrected"
    prefix = f"inclusive_{args.collision}_{shard.sample}_{args.lepton}_{correction}"
    candidates = sorted(Path.cwd().glob(prefix + "*.root"))
    require(len(candidates) == 1,
            f"Expected one ROOT output for {shard.sample}; found {candidates}")
    result = candidates[0]
    require(result.stat().st_size > 0, f"Empty ROOT output: {result}")
    shard.suffix = result.name[len(prefix):]
    shard.output = run_dir / "shards" / result.name
    shutil.move(str(result), str(shard.output))
    return shard


def validate_shards(shards):
    """Check real ROOT integrity and compare metadata against the process logs."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    for shard in shards:
        f = ROOT.TFile.Open(str(shard.output), "READ")
        try:
            require(f and not f.IsZombie() and not f.TestBit(ROOT.TFile.kRecovered),
                    f"Cannot open intact shard {shard.output}")
            events = f.Get("Metadata/nEvents")
            sample = f.Get("Metadata/sampleName")
            input_list = f.Get("Metadata/inputFileList")
            require(events and int(events.GetVal()) == shard.events,
                    f"Event count differs from log: {shard.output}")
            require(sample and str(sample.GetTitle()) == shard.sample,
                    f"Unexpected sample metadata: {shard.output}")
            require(input_list and str(input_list.GetTitle()) == str(shard.input_list),
                    f"Unexpected input list metadata: {shard.output}")
        finally:
            if f:
                f.Close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collision", default="PbPb23")
    p.add_argument("--sample-name", required=True)
    p.add_argument("--lepton", choices=("muon", "electron"), required=True)
    p.add_argument("--input-list", required=True)
    p.add_argument("--corrected-electrons", action="store_true")
    p.add_argument("--weight-file", default="")
    p.add_argument("--no-trigger", action="store_true")
    p.add_argument("--centrality-only", action="store_true")
    p.add_argument("--study-jet-matching", action="store_true")
    p.add_argument("--weight-file-cen0-30", default="")
    p.add_argument("--weight-file-cen30-80", default="")
    p.add_argument("--jobs", type=int, default=8, help="Maximum concurrent ROOT processes")
    p.add_argument("--shards", type=int, default=None,
                   help="Number of input groups; defaults to --jobs")
    p.add_argument("--cache-factor", type=float, default=1.0,
                   help="ROOT_TTREECACHE_SIZE factor (default 1)")
    p.add_argument("--work-dir", default="parallel_runs", help="Parent of unique run directories")
    p.add_argument("--output", help="New output path; defaults to the analyzer's serial filename")
    p.add_argument("--finalizer", default=str(Path(__file__).resolve().with_name(
        "finalize_parallel_Zll.py")), help="Validated finalizer script")
    return p.parse_args()


def main():
    args = parse_args()
    started = time.monotonic()
    require(Path(MACRO).is_file(), "Run this wrapper from the analysis directory")
    require(Path(args.finalizer).is_file(), f"Missing finalizer: {args.finalizer}")
    require(shutil.which("root") and shutil.which("hadd"), "ROOT/hadd not found in PATH")
    require(SAFE_NAME.fullmatch(args.collision) and SAFE_NAME.fullmatch(args.sample_name),
            "Collision and sample names may only contain letters, numbers, '.', '_' and '-'")
    require(args.jobs > 0 and (args.shards is None or args.shards > 0),
            "--jobs and --shards must be positive")
    require(args.cache_factor >= 0 and args.cache_factor < float("inf"),
            "--cache-factor must be finite and nonnegative")
    require(not args.corrected_electrons or args.lepton == "electron",
            "--corrected-electrons requires --lepton electron")
    if args.output:
        require(not Path(args.output).exists(), f"Output already exists: {args.output}")
        require(Path(args.output).parent.is_dir(), "Output parent directory does not exist")

    files = read_input_list(args.input_list)
    require(files, "Input file list is empty")
    require(len(set(files)) == len(files), "Duplicate paths in the input list")
    groups = list(partition(files, args.shards or args.jobs))
    workers = min(args.jobs, len(groups))

    base = Path(args.work_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=args.sample_name + "_", dir=base))
    for name in ("lists", "logs", "shards"):
        (run_dir / name).mkdir()
    token = uuid.uuid4().hex[:12]
    env = os.environ.copy()
    env["ROOT_TTREECACHE_SIZE"] = str(args.cache_factor)
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Input files: {len(files)}; shards: {len(groups)}; jobs: {workers}", flush=True)

    shards = []
    for i, group in enumerate(groups):
        name = f"part_{i:04d}"
        path = run_dir / "lists" / (name + ".txt")
        path.write_text("\n".join(group) + "\n")
        # Preserve the sample-name semantics (including the analyzer's data tag).
        shard_sample = f"{args.sample_name}_parallel_{token}_{name}"
        shards.append(Shard(i, shard_sample, path, run_dir / "logs" / (name + ".log")))

    manifest = dict(vars(args), run_directory=str(run_dir), files=len(files),
                    commands=[root_call(args, s.sample, s.input_list) for s in shards])
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_shard, args, shard, run_dir, env): shard
                   for shard in shards}
        for future in as_completed(futures):
            shard = futures[future]
            try:
                result = future.result()
                print(f"Completed part {result.index:04d}: {result.events} events", flush=True)
            except Exception as exc:
                failures.append((shard.index, str(exc)))
                print(f"FAILED part {shard.index:04d}: {exc}", file=sys.stderr, flush=True)
    require(not failures, f"{len(failures)} shard(s) failed; no merge performed. See {run_dir}/logs")
    validate_shards(shards)
    require(len({s.suffix for s in shards}) == 1, "Shard output naming differs")

    correction = "corrected" if args.corrected_electrons else "uncorrected"
    serial_name = (f"inclusive_{args.collision}_{args.sample_name}_{args.lepton}_{correction}"
                   + shards[0].suffix)
    output = Path(args.output or serial_name).resolve()
    require(not output.exists(), f"Output already exists: {output}; shards retained in {run_dir}")
    raw = run_dir / "merged_raw.root"
    print(f"All shards validated: {sum(s.events for s in shards)} events", flush=True)

    run_logged(["hadd", str(raw)] + [str(s.output) for s in shards],
               run_dir / "logs" / "hadd.log", env)
    print("hadd completed", flush=True)
    final_log = run_dir / "logs" / "finalize.log"
    run_logged([sys.executable, str(Path(args.finalizer).resolve()),
                "--merged", str(raw), "--output", str(output),
                "--sample-name", args.sample_name, "--input-list", args.input_list]
               + [str(s.output) for s in shards], final_log, env)
    print(final_log.read_text(), end="", flush=True)
    require(output.is_file() and output.stat().st_size > 0, "Finalizer produced no output")
    print(f"Total wrapper wall time: {time.monotonic() - started:.2f} s", flush=True)
    print(f"Run directory retained: {run_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
