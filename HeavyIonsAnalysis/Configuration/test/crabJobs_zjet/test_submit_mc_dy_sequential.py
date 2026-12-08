"""Offline tests for the DY partition manifest and sequential submission."""

import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

api = types.ModuleType("CRABAPI.RawCommand")
api.crabCommand = None
with patch.dict(sys.modules, {"CRABAPI": types.ModuleType("CRABAPI"),
                              "CRABAPI.RawCommand": api}):
    import submit_mc_dy_sequential as driver


def fake_config():
    return types.SimpleNamespace(**{name: types.SimpleNamespace()
                                    for name in ("General", "JobType", "Data", "Site")})


class DYPartitionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_cwd = Path.cwd()
        self.addCleanup(os.chdir, self.old_cwd)
        os.chdir(self.tmp.name)
        self.files = ["/store/mc/file{:04d}.root".format(i) for i in range(1942)]
        self.config_path = Path(driver.__file__).resolve().with_name(
            "crab_mc_leptons_DYto2L2Jets.py")

    def create_manifest(self):
        with patch.object(driver.subprocess, "check_output",
                          return_value="\n".join(reversed(self.files))):
            return driver.load_or_create_manifest(100)

    def test_partition_coverage_and_config(self):
        manifest = self.create_manifest()
        self.assertEqual(driver.partition_sizes(manifest), [100] * 19 + [42])
        util = types.ModuleType("CRABClient.UserUtilities")
        util.config = fake_config
        seen = []
        with patch.dict(sys.modules, {"CRABClient": types.ModuleType("CRABClient"),
                                      "CRABClient.UserUtilities": util}):
            for part in range(20):
                with patch.dict(os.environ, {"DY_MC_MANIFEST": str(driver.MANIFEST.resolve()),
                                             "DY_MC_PARTITION": str(part)}):
                    cfg = runpy.run_path(str(self.config_path))["config"]
                self.assertEqual(cfg.General.requestName,
                                 "PbPb23_MC_DYto2L2Jets_v2_full_part{:03d}".format(part))
                self.assertEqual(cfg.Data.outputDatasetTag, cfg.General.requestName)
                self.assertEqual(cfg.Data.unitsPerJob, 1)
                self.assertEqual(cfg.Data.totalUnits, -1)
                seen.extend(cfg.Data.userInputFiles)
        self.assertEqual(seen, self.files)

    def test_resume_reuses_manifest(self):
        manifest = self.create_manifest()
        with patch.object(driver.subprocess, "check_output") as query:
            self.assertEqual(driver.load_or_create_manifest(None), manifest)
            with self.assertRaises(RuntimeError):
                driver.load_or_create_manifest(50)
            query.assert_not_called()

    def test_missing_manifest_with_existing_tasks_stops(self):
        driver.project_path(0).mkdir()
        with self.assertRaises(RuntimeError):
            driver.load_or_create_manifest(100)

    def test_no_submission_without_explicit_partition(self):
        util = types.ModuleType("CRABClient.UserUtilities")
        util.config = fake_config
        with patch.dict(sys.modules, {"CRABClient": types.ModuleType("CRABClient"),
                                      "CRABClient.UserUtilities": util}):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    runpy.run_path(str(self.config_path))

    def test_sequential_tasks_and_deferred_retries(self):
        manifest = {"dataset": driver.DATASET, "files_per_task": 2,
                    "files": self.files[:5]}
        driver.MANIFEST.write_text(json.dumps(manifest))
        events = []
        failed = {"1": (0, None)}

        def submit(command, env):
            part = int(env["DY_MC_PARTITION"])
            events.append(("submit", part))
            driver.project_path(part).mkdir()

        def wait(project, interval, **kwargs):
            part = int(project.name[-3:])
            self.assertEqual(kwargs["expected_jobs"], [2, 2, 1][part])
            events.append(("wait", part))
            return failed if part == 0 and not kwargs.get("previous") else {}

        def retry(command, **kwargs):
            self.assertEqual(command, "resubmit")
            self.assertEqual(kwargs["jobids"], "1")
            events.append(("retry", 0))
            return {"commandStatus": "SUCCESS"}

        with patch.object(driver, "__file__", str(Path.cwd() / "driver.py")):
            with patch.object(sys, "argv", ["driver"]):
                with patch.object(driver.subprocess, "check_call", side_effect=submit):
                    with patch.object(driver, "wait_for_completion", side_effect=wait):
                        with patch.object(driver, "crabCommand", side_effect=retry):
                            driver.main()
        self.assertEqual(events, [("submit", 0), ("wait", 0),
                                  ("submit", 1), ("wait", 1),
                                  ("submit", 2), ("wait", 2),
                                  ("wait", 0), ("retry", 0), ("wait", 0)])


if __name__ == "__main__":
    unittest.main()
