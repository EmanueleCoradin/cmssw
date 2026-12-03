#!/usr/bin/env python3
"""Submit the PbPb data partitions sequentially, waiting for stage-out."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from CRABAPI.RawCommand import crabCommand


def wait_for_completion(project, interval):
    incomplete = 0
    while True:
        result = crabCommand("status", dir=str(project))
        db = result.get("dbStatus", "")
        dag = result.get("dagStatus", "")
        status = result.get("status", "")
        counts = result.get("jobsPerStatus", {})
        print("{}: server={}, scheduler={}, jobs={}".format(
            project.name, db, dag, counts), flush=True)

        # A killed task can still have stale RUNNING scheduler information.
        if (any("FAIL" in state or "KILL" in state
                for state in (db, dag, status))
                or counts.get("failed", 0) > 0):
            raise RuntimeError("Task failed or was killed: {}".format(project))

        if result.get("commandStatus") == "FAILED":
            raise RuntimeError("CRAB status query failed: {}".format(project))

        # With LumiBased splitting, every job must be finished and the
        # scheduler must report COMPLETED before another task is submitted.
        if (db in ("SUBMITTED", "COMPLETED")
                and dag == "COMPLETED"
                and counts.get("finished", 0) > 0
                and all(state == "finished" or count == 0
                        for state, count in counts.items())
                and not result.get("statusFailureMsg")):
            return

        # Allow a few incomplete polls during task bootstrap, but never
        # advance the sequence based on missing information.
        if not counts or result.get("statusFailureMsg"):
            incomplete += 1
            if incomplete >= 3:
                raise RuntimeError("Cannot verify task status: {}".format(project))
        else:
            incomplete = 0

        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-prime", type=int, choices=range(4), default=0,
                        help="First partition to process (default: 0)")
    parser.add_argument("--last-prime", type=int, choices=range(4), default=3,
                        help="Last partition to process (default: 3)")
    if args.first_prime > args.last_prime:
        parser.error("--first-prime must be <= --last-prime")
    parser.add_argument("--poll-seconds", type=int, default=600,
                        help="Polling interval in seconds (default: 600)")
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")

    os.chdir(str(Path(__file__).resolve().parent))
    # Prevent overlapping instances of the sequential driver in this directory.
    with open(".crab_data_sequence.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for prime in range(args.first_prime, args.last_prime + 1):
            project = Path("crab_PbPb23_DATA_HIPhysicsRawPrime{}_v2_4parts_retry1".format(prime))
            if not project.exists():
                env = dict(os.environ, HI_PHYSICS_RAW_PRIME=str(prime))
                subprocess.check_call(
                    ["crab", "submit", "-c", "crab_data_leptons.py"], env=env)
                if not project.is_dir():
                    raise RuntimeError("Missing CRAB project: {}".format(project))
            else:
                print("Monitoring existing task {}".format(project), flush=True)

            wait_for_completion(project, args.poll_seconds)

        print("All requested partitions completed successfully.", flush=True)


if __name__ == "__main__":
    main()
