"""Offline tests of the sequential driver; no grid credentials required."""

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


# Provide the CRAB API import without requiring a CRAB installation.
api = types.ModuleType("CRABAPI.RawCommand")
api.crabCommand = None
spec = importlib.util.spec_from_file_location(
    "driver", Path(__file__).with_name("submit_data_sequential.py"))
driver = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"CRABAPI": types.ModuleType("CRABAPI"),
                              "CRABAPI.RawCommand": api}):
    spec.loader.exec_module(driver)


def snapshot(dag, states, retries=0, db="SUBMITTED"):
    return {
        "commandStatus": "SUCCESS", "dbStatus": db, "dagStatus": dag,
        "status": dag, "jobsPerStatus": dict(Counter(states.values())),
        "jobList": [[state, jobid] for jobid, state in states.items()],
        "jobs": {jobid: {"Retries": retries} for jobid in states},
    }


class SchedulerTest(unittest.TestCase):
    def test_active_tail_threshold(self):
        for running, transferring, failed, idle, expected in (
                (2, 0, 2, 0, True),
                (5, 5, 2, 0, True),
                (0, 10, 0, 0, True),
                (11, 0, 0, 0, False),
                (5, 6, 0, 0, False),
                (0, 0, 2, 0, False),
                (2, 0, 0, 1, False)):
            with self.subTest(running=running, transferring=transferring,
                              failed=failed, idle=idle):
                jobs = (["running"] * running + ["transferring"] * transferring
                        + ["failed"] * failed + ["idle"] * idle)
                jobs += ["finished"] * (100 - len(jobs))
                states = {str(i): state for i, state in enumerate(jobs, 1)}
                self.assertEqual(driver.in_transfer_tail(states, 10), expected)
                self.assertFalse(driver.in_transfer_tail(states, 0))

    def test_running_tail_releases_next_partition(self):
        states = {str(i): "finished" for i in range(1, 97)}
        states.update({"97": "running", "98": "running",
                       "99": "failed", "100": "failed"})
        with patch.object(driver, "crabCommand",
                          return_value=snapshot("RUNNING", states)) as query:
            self.assertIsNone(driver.wait_for_completion(
                Path("task"), 1, transfer_tail_percent=10, expected_jobs=100))
        query.assert_called_once()

    def test_waits_until_transfers_drain(self):
        active = snapshot("RUNNING", {"1": "failed", "2": "transferring"})
        terminal = snapshot("FAILED", {"1": "failed", "2": "finished"})
        with patch.object(driver, "crabCommand", side_effect=[active, terminal]) as query:
            with patch.object(driver.time, "sleep"):
                failed = driver.wait_for_completion(Path("task"), 1)
        self.assertEqual(list(failed), ["1"])
        self.assertEqual(query.call_count, 2)

    def test_stale_status_after_resubmit(self):
        old = snapshot("FAILED", {"1": "failed", "2": "finished"})
        new = snapshot("FAILED", {"1": "failed", "2": "finished"}, retries=1)
        with patch.object(driver, "crabCommand", side_effect=[old, new]) as query:
            with patch.object(driver.time, "sleep"):
                failed = driver.wait_for_completion(Path("task"), 1, {"1": (0, None)})
        self.assertEqual(failed, {"1": (1, None)})
        self.assertEqual(query.call_count, 2)

    def test_all_failed_stops(self):
        with patch.object(driver, "crabCommand",
                          return_value=snapshot("FAILED", {"1": "failed"})):
            with self.assertRaises(RuntimeError):
                driver.wait_for_completion(Path("task"), 1)

    def test_killed_stops(self):
        with patch.object(driver, "crabCommand",
                          return_value=snapshot("RUNNING", {"1": "running"}, db="KILLED")):
            with self.assertRaises(RuntimeError):
                driver.wait_for_completion(Path("task"), 1)

    def test_inconsistent_status_is_not_accepted(self):
        result = snapshot("FAILED", {"1": "failed", "2": "finished"})
        result["jobsPerStatus"]["failed"] = 2
        self.assertIsNone(driver.job_snapshot(result))

    def test_ele20_project_names(self):
        self.assertEqual(driver.project_path(3).name,
                         "crab_PbPb23_DATA_HIPhysicsRawPrime3_v3_HLT_HIEle20Gsf_32parts")
        self.assertEqual(driver.project_path(31).name,
                         "crab_PbPb23_DATA_HIPhysicsRawPrime31_v3_HLT_HIEle20Gsf_32parts")

    def test_retry_after_all_initial_tasks(self):
        failed = {"1": (0, None)}
        with tempfile.TemporaryDirectory() as tmp:
            import os
            original = os.getcwd()
            try:
                for prime in (0, 1):
                    (Path(tmp) / driver.project_path(prime)).mkdir(parents=True)
                with patch.object(driver, "__file__", str(Path(tmp) / "driver.py")):
                    with patch.object(sys, "argv", ["driver", "--last-prime", "1"]):
                        with patch.object(driver, "wait_for_completion",
                                          side_effect=[failed, {}, failed, {}]) as wait:
                            with patch.object(driver, "crabCommand",
                                              return_value={"commandStatus": "SUCCESS"}) as retry:
                                driver.main()
                self.assertEqual([call.args[0] for call in wait.call_args_list],
                                 [driver.project_path(i) for i in (0, 1, 0, 0)])
                retry.assert_called_once_with("resubmit", dir=str(driver.project_path(0)), jobids="1")
                self.assertEqual(wait.call_args_list[-1].kwargs["previous"], failed)
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
