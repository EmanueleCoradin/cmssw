#!/usr/bin/env python3
"""Process PbPb partitions with overlapping job tails, then retry failed jobs."""

import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import subprocess
import time

from contextlib import ExitStack
from CRABAPI.RawCommand import crabCommand


def task_path(name):
    """Recognize legacy tasks during migration; never silently choose duplicates."""
    legacy = Path(name)
    target = Path("tasks") / name
    if legacy.exists() and target.exists():
        raise RuntimeError("Duplicate CRAB project: {}".format(name))
    return legacy if legacy.exists() else target


def project_path(prime):
    return task_path("crab_PbPb23_DATA_HIPhysicsRawPrime{}_v3_HLT_HIEle20Gsf_32parts".format(prime))


def job_snapshot(result):
    """Return {job ID: state} only for a complete, consistent status report."""
    if result.get("statusFailureMsg") or not result.get("jobList"):
        return None
    states = {str(jobid): state for state, jobid in result["jobList"]}
    counts = {state: n for state, n in result.get("jobsPerStatus", {}).items() if n}
    if (len(states) != len(result["jobList"])
            or dict(Counter(states.values())) != counts
            or not all(jobid.isdigit() for jobid in states)):
        return None
    return states


def attempt_signature(result, jobid):
    info = result.get("jobs", {}).get(jobid, {})
    return info.get("Retries"), info.get("JobIds")


def in_transfer_tail(states, percent):
    """True when only a small fraction of jobs are running or transferring."""
    counts = Counter(states.values())
    active = counts["running"] + counts["transferring"]
    return (percent > 0
            and counts["finished"] > 0
            and 0 < active
            and 100 * active <= percent * len(states)
            and set(counts) <= {"finished", "failed", "running", "transferring"})


def wait_for_completion(project, interval, previous=None, transfer_tail_percent=0,
                        expected_jobs=None):
    """Return failed IDs and retry signatures once all jobs terminate.

    In the first pass only, a positive transfer_tail_percent permits returning
    None early when only a small fraction of jobs are running or transferring.

    After resubmission, require evidence of a new attempt for every requested
    job before accepting another terminal status (the scheduler cache can lag).
    """
    incomplete = 0
    pending = dict(previous or {})
    while True:
        result = crabCommand("status", dir=str(project))
        db = result.get("dbStatus") or ""
        dag = result.get("dagStatus") or ""
        status = result.get("status") or ""
        counts = result.get("jobsPerStatus", {})
        print("{}: server={}, scheduler={}, jobs={}".format(
            project.name, db, dag, counts), flush=True)

        if (result.get("commandStatus") == "FAILED"
                or "FAIL" in db or any("KILL" in s for s in (db, dag, status))):
            raise RuntimeError("Task/status failed or was killed: {}".format(project))

        states = job_snapshot(result)
        if states is None:
            incomplete += 1
        else:
            for jobid, old in list(pending.items()):
                if jobid not in states:
                    continue
                new = attempt_signature(result, jobid)
                changed = any(value is not None and value != before
                              for value, before in zip(new, old))
                if states[jobid] != "failed" or changed:
                    del pending[jobid]

            # Do not interpret a stale terminal snapshot as the outcome of a retry.
            terminal = (db in ("SUBMITTED", "COMPLETED")
                        and dag in ("COMPLETED", "FAILED")
                        and all(s in ("finished", "failed") for s in states.values()))
            if terminal and not pending:
                if expected_jobs is not None and len(states) != expected_jobs:
                    raise RuntimeError('Expected {} jobs, found {}: {}'.format(
                        expected_jobs, len(states), project))
                failed = {j: attempt_signature(result, j)
                          for j, state in states.items() if state == "failed"}
                if not failed and dag != "COMPLETED":
                    raise RuntimeError("Inconsistent terminal status: {}".format(project))
                if failed and "finished" not in states.values():
                    raise RuntimeError("No successful jobs; investigate before continuing: {}".format(project))
                print("{}: failed job IDs: {}".format(
                    project.name, ",".join(sorted(failed, key=int)) or "none"), flush=True)
                return failed
            if (previous is None and not terminal and db == "SUBMITTED"
                    and dag == "RUNNING"
                    and in_transfer_tail(states, transfer_tail_percent)):
                if expected_jobs is not None and len(states) != expected_jobs:
                    raise RuntimeError("Expected {} jobs, found {}: {}".format(
                        expected_jobs, len(states), project))
                running = sum(s == "running" for s in states.values())
                transferring = sum(s == "transferring" for s in states.values())
                print("{}: active job tail ({}/{} jobs: {} running, {} transferring); "
                      "releasing next partition.".format(
                          project.name, running + transferring, len(states), running, transferring), flush=True)
                return None
            incomplete = incomplete + 1 if terminal and pending else 0

        if incomplete >= 6:
            raise RuntimeError("Cannot verify current task/attempt status: {}".format(project))
        time.sleep(interval)


def report_failures(failures):
    print("Failed jobs by partition:", flush=True)
    for prime, failed in failures.items():
        print("  Prime{}: {}".format(prime, ",".join(sorted(failed, key=int)) or "none"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-prime", type=int, choices=range(32), default=0,
                        help="First partition to process (default: 0)")
    parser.add_argument("--last-prime", type=int, choices=range(32), default=31,
                        help="Last partition to process (default: 31)")
    parser.add_argument("--poll-seconds", type=int, default=600,
                        help="Polling interval in seconds (default: 600)")
    parser.add_argument("--retry-rounds", type=int, default=1,
                        help="Deferred retry rounds per invocation (default: 1; 0 disables)")
    parser.add_argument("--transfer-tail-percent", type=int, default=10,
                        help="Maximum percentage of jobs still running or transferring before submitting the next partition "
                             "(default: 10; 0 disables overlap)")
    args = parser.parse_args()
    if args.first_prime > args.last_prime:
        parser.error("--first-prime must be <= --last-prime")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    if args.retry_rounds < 0:
        parser.error("--retry-rounds must be nonnegative")
    if not 0 <= args.transfer_tail_percent <= 100:
        parser.error("--transfer-tail-percent must be between 0 and 100")

    os.chdir(str(Path(__file__).resolve().parent))
    Path("tasks").mkdir(exist_ok=True)
    with ExitStack() as locks:
        for prime in range(args.first_prime, args.last_prime + 1):
            lock = locks.enter_context(
                open(f".crab_data_prime{prime}.lock", "a")
            )
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = {}
        # First pass: overlap at most two partitions, without resubmitting failures.
        draining_prime = None
        for prime in range(args.first_prime, args.last_prime + 1):
            project = project_path(prime)
            if not project.exists():
                env = dict(os.environ, HI_PHYSICS_RAW_PRIME=str(prime))
                subprocess.check_call(
                    ["crab", "submit", "-c", "crab_data_leptons.py"], env=env)
                if not project.is_dir():
                    raise RuntimeError("Missing CRAB project: {}".format(project))
            else:
                print("Monitoring existing task {}".format(project), flush=True)

            # The next task is now submitted; finish draining its predecessor
            # before allowing another partition to enter the pipeline.
            if draining_prime is not None:
                failures[draining_prime] = wait_for_completion(
                    project_path(draining_prime), args.poll_seconds)
                draining_prime = None

            tail_percent = (args.transfer_tail_percent
                            if prime < args.last_prime else 0)
            failed = wait_for_completion(project, args.poll_seconds,
                                         transfer_tail_percent=tail_percent)
            if failed is None:
                draining_prime = prime
            else:
                failures[prime] = failed

        report_failures(failures)

        # Retry phase: recheck the live status, submit only still-failed IDs,
        # and drain each retry task before starting the next one.
        for round_number in range(1, args.retry_rounds + 1):
            if not any(failures.values()):
                break
            print("Deferred retry round {}".format(round_number), flush=True)
            for prime, failed in failures.items():
                if not failed:
                    continue
                project = project_path(prime)
                failed = wait_for_completion(project, args.poll_seconds)
                if not failed:
                    failures[prime] = {}
                    continue
                jobids = ",".join(sorted(failed, key=int))
                print("Resubmitting Prime{} jobs {}".format(prime, jobids), flush=True)
                result = crabCommand("resubmit", dir=str(project), jobids=jobids)
                if result.get("commandStatus", result.get("status")) != "SUCCESS":
                    raise RuntimeError("Resubmission not accepted: {}".format(project))
                failures[prime] = wait_for_completion(project, args.poll_seconds, previous=failed)
            report_failures(failures)

        if any(failures.values()):
            raise SystemExit("Some jobs remain failed; inspect the summary before restarting.")
        print("All requested partitions completed successfully.", flush=True)


if __name__ == "__main__":
    main()
