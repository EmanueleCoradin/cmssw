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
    import submit_mc_sequential as driver

DATASET, REQUEST, MANIFEST, _, _, _ = driver.campaign_parameters('DY')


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
            return driver.load_or_create_manifest(100, DATASET, REQUEST, MANIFEST)

    def test_legacy_task_and_duplicate_detection(self):
        target = driver.project_path(0, REQUEST)
        self.assertEqual(target.parent, Path("tasks"))
        legacy = Path(target.name)
        legacy.mkdir()
        self.assertEqual(driver.project_path(0, REQUEST), legacy)
        target.mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            driver.project_path(0, REQUEST)

    def test_campaign_parameters(self):
        for sample in ("DY", "DYto2Tau", "TT", "singleT", "singleTbar",
                       "WminusToEminusNu", "WminusToMuminusNu",
                       "WplusToEplusNu", "WplusToMuplusNu"):
            with self.subTest(sample=sample):
                dataset, request, manifest, lock, env, config = driver.campaign_parameters(sample)
                self.assertEqual(manifest.name, "." + sample.lower() + "_mc_full_manifest.json")
                self.assertEqual(lock, ".crab_" + sample.lower() + "_sequence.lock")
                self.assertEqual(env, sample.upper() + "_MC")
                self.assertTrue(dataset.endswith("-v{}/MINIAODSIM".format(
                    3 if sample in ("DY", "TT") else 2)))
                name = "DYto2L2Jets" if sample == "DY" else sample
                self.assertEqual(request, "PbPb23_MC_" + name + "_v2_full")
                self.assertEqual(config, "crab_mc_leptons_" + name +
                                 (".py" if sample == "DY" else "_full.py"))

    def test_partition_coverage_and_config(self):
        manifest = self.create_manifest()
        self.assertEqual(driver.partition_sizes(manifest), [100] * 19 + [42])
        util = types.ModuleType("CRABClient.UserUtilities")
        util.config = fake_config
        seen = []
        with patch.dict(sys.modules, {"CRABClient": types.ModuleType("CRABClient"),
                                      "CRABClient.UserUtilities": util}):
            for part in range(20):
                with patch.dict(os.environ, {"DY_MC_MANIFEST": str(MANIFEST.resolve()),
                                             "DY_MC_PARTITION": str(part)}):
                    cfg = runpy.run_path(str(self.config_path))["config"]
                self.assertEqual(cfg.General.requestName,
                                 "PbPb23_MC_DYto2L2Jets_v2_full_part{:03d}".format(part))
                self.assertEqual(cfg.Data.outputDatasetTag, cfg.General.requestName)
                self.assertEqual(cfg.General.workArea, 'tasks')
                self.assertEqual(cfg.Data.unitsPerJob, 1)
                self.assertEqual(cfg.Data.totalUnits, -1)
                seen.extend(cfg.Data.userInputFiles)
        self.assertEqual(seen, self.files)

    def test_resume_reuses_manifest(self):
        manifest = self.create_manifest()
        with patch.object(driver.subprocess, "check_output") as query:
            self.assertEqual(driver.load_or_create_manifest(None, DATASET, REQUEST, MANIFEST), manifest)
            with self.assertRaises(RuntimeError):
                driver.load_or_create_manifest(50, DATASET, REQUEST, MANIFEST)
            query.assert_not_called()

    def test_missing_manifest_with_existing_tasks_stops(self):
        driver.project_path(0, REQUEST).mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            driver.load_or_create_manifest(100, DATASET, REQUEST, MANIFEST)

    def test_no_submission_without_explicit_partition(self):
        util = types.ModuleType("CRABClient.UserUtilities")
        util.config = fake_config
        with patch.dict(sys.modules, {"CRABClient": types.ModuleType("CRABClient"),
                                      "CRABClient.UserUtilities": util}):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    runpy.run_path(str(self.config_path))

    def test_sequential_tasks_and_deferred_retries(self):
        manifest = {"dataset": DATASET, "files_per_task": 2,
                    "files": self.files[:5]}
        MANIFEST.write_text(json.dumps(manifest))
        events = []
        failed = {"1": (0, None)}

        def submit(command, env):
            part = int(env["DY_MC_PARTITION"])
            events.append(("submit", part))
            driver.project_path(part, REQUEST).mkdir(parents=True)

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
            with patch.object(sys, "argv", ["driver", "--sample", "DY"]):
                with patch.object(driver.subprocess, "check_call", side_effect=submit):
                    with patch.object(driver, "wait_for_completion", side_effect=wait):
                        with patch.object(driver, "crabCommand", side_effect=retry):
                            driver.main()
        self.assertEqual(events, [("submit", 0), ("wait", 0),
                                  ("submit", 1), ("wait", 1),
                                  ("submit", 2), ("wait", 2),
                                  ("wait", 0), ("retry", 0), ("wait", 0)])

    def test_multiple_overlapping_tails_and_restart(self):
        manifest = {"dataset": DATASET, "files_per_task": 2,
                    "files": self.files[:7]}
        MANIFEST.write_text(json.dumps(manifest))
        for resume in (False, True):
            with self.subTest(resume=resume):
                events = []
                if resume:
                    # Simulate interruption immediately after submitting the successor.
                    for part in (2, 3):
                        driver.project_path(part, REQUEST).rmdir()
                def submit(command, env):
                    part = int(env["DY_MC_PARTITION"])
                    events.append(("submit", part))
                    driver.project_path(part, REQUEST).mkdir(parents=True)

                def wait(project, interval, **kwargs):
                    part = int(project.name[-3:])
                    tail = kwargs.get("transfer_tail_percent", 0)
                    self.assertEqual(kwargs["expected_jobs"], [2, 2, 2, 1][part])
                    events.append(("wait", part, tail))
                    return None if tail and part < 3 else {}

                with patch.object(driver, "__file__", str(Path.cwd() / "driver.py")), \
                     patch.object(sys, "argv", ["driver", "--sample", "DY"]), \
                     patch.object(driver.subprocess, "check_call", side_effect=submit), \
                     patch.object(driver, "wait_for_completion", side_effect=wait):
                    driver.main()
                expected = [("submit", 0), ("wait", 0, 10),
                            ("submit", 1), ("wait", 1, 10),
                            ("submit", 2), ("wait", 2, 10),
                            ("submit", 3), ("wait", 3, 0),
                            ("wait", 0, 0), ("wait", 1, 0), ("wait", 2, 0)]
                if resume:
                    expected = [e for e in expected if e not in
                                (("submit", 0), ("submit", 1))]
                self.assertEqual(events, expected)

    def test_selected_partition_range(self):
        manifest = {"dataset": DATASET, "files_per_task": 2,
                    "files": self.files[:12]}
        MANIFEST.write_text(json.dumps(manifest))
        driver.project_path(0, REQUEST).mkdir(parents=True)
        driver.project_path(1, REQUEST).mkdir(parents=True)
        events = []
        failed = {"1": (0, None)}

        def submit(command, env):
            part = int(env["DY_MC_PARTITION"])
            events.append(("submit", part))
            driver.project_path(part, REQUEST).mkdir(parents=True)

        def wait(project, interval, **kwargs):
            part = int(project.name[-3:])
            tail = kwargs.get("transfer_tail_percent", 0)
            events.append(("wait", part, tail))
            self.assertEqual(kwargs["expected_jobs"], 2)
            if part == 2 and tail:
                return None
            if part == 2 and not kwargs.get("previous"):
                return failed
            return {}

        def retry(command, **kwargs):
            self.assertEqual(command, "resubmit")
            self.assertEqual(kwargs["dir"], str(driver.project_path(2, REQUEST)))
            self.assertEqual(kwargs["jobids"], "1")
            events.append(("retry", 2))
            return {"commandStatus": "SUCCESS"}

        with patch.object(driver, "__file__", str(Path.cwd() / "driver.py")), \
             patch.object(sys, "argv", ["driver", "--sample", "DY", "--first-part", "2", "--last-part", "3"]), \
             patch.object(driver.subprocess, "check_call", side_effect=submit), \
             patch.object(driver, "wait_for_completion", side_effect=wait), \
             patch.object(driver, "crabCommand", side_effect=retry):
            driver.main()
        self.assertEqual(events, [("submit", 2), ("wait", 2, 10),
                                  ("submit", 3), ("wait", 3, 0), ("wait", 2, 0),
                                  ("wait", 2, 0), ("retry", 2), ("wait", 2, 0)])
        self.assertFalse(driver.project_path(4, REQUEST).exists())

    def test_tail_release_requires_expected_job_count(self):
        result = {"dbStatus": "SUBMITTED", "dagStatus": "RUNNING",
                  "jobList": [("finished", str(i)) for i in range(1, 10)]
                             + [("transferring", "10")],
                  "jobsPerStatus": {"finished": 9, "transferring": 1}}
        with patch.dict(driver.wait_for_completion.__globals__,
                        {"crabCommand": lambda *args, **kwargs: result}):
            with self.assertRaises(RuntimeError):
                driver.wait_for_completion(driver.project_path(0, REQUEST), 1,
                                           transfer_tail_percent=10, expected_jobs=100)
            self.assertIsNone(driver.wait_for_completion(
                driver.project_path(0, REQUEST), 1, transfer_tail_percent=10, expected_jobs=10))


if __name__ == "__main__":
    unittest.main()
