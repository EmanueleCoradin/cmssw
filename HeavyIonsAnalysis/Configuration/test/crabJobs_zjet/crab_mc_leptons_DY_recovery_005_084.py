import os

os.environ["DY_MC_MANIFEST"] = ".dy_mc_full_manifest.json"
os.environ["DY_MC_PARTITION"] = "5"

from crab_mc_leptons_DYto2L2Jets import config

config.General.requestName = "PbPb23_MC_DYto2L2Jets_v2_recovery_part005_job084"
config.Data.outputDatasetTag = config.General.requestName

config.Data.userInputFiles = [
    "/store/mc/HINPbPbSpring23MiniAOD/DYto2L-2Jets_MLL-50_TuneCP5_5p36TeV_amcatnloFXFX-pythia8/MINIAODSIM/132X_mcRun3_2023_realistic_HI_v9-v3/2560000/4a938c5e-9e61-4aa5-aeeb-579ecc937cbf.root"
]
