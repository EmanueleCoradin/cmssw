import os
import json

os.environ["DY_MC_MANIFEST"] = ".dy_mc_full_manifest.json"
os.environ["DY_MC_PARTITION"] = "14"

from crab_mc_leptons_DYto2L2Jets import config

with open(".dy_mc_full_manifest.json") as f:
    manifest = json.load(f)

config.General.requestName = "PbPb23_MC_DYto2L2Jets_v2_recovery_part014_job092"
config.Data.outputDatasetTag = config.General.requestName

config.Data.userInputFiles = [
    manifest["files"][14 * manifest["files_per_task"] + 91]
]
