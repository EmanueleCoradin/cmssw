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

    def test_legacy_and_new_names(self):
        self.assertEqual(driver.project_path(3).name,
                         "crab_PbPb23_DATA_HIPhysicsRawPrime3_v2_4parts_retry1")
        self.assertEqual(driver.project_path(31).name,
                         "crab_PbPb23_DATA_HIPhysicsRawPrime31_v2_32parts_retry1")

    def test_retry_after_all_initial_tasks(self):
        failed = {"1": (0, None)}
        with tempfile.TemporaryDirectory() as tmp:
            import os
            original = os.getcwd()
            try:
                for prime in (0, 1):
                    (Path(tmp) / driver.project_path(prime)).mkdir()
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
