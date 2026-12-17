import json
import os
from pathlib import Path

from CRABClient.UserUtilities import config
config = config()
config.General.workArea = 'tasks'

config.General.requestName = 'PbPb23_MC_ZZto2L2Q_v2_full'

config.JobType.pluginName = 'Analysis'
# Name of the CMSSW configuration file
config.JobType.psetName = 'forest_miniAOD_run3_MC_leptons.py'
config.JobType.numCores = 2
config.JobType.maxMemoryMB = 5000
config.JobType.maxJobRuntimeMin = 500
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = '/ZZto2L2Q_TuneCP5_5p36TeV_powheg-pythia8/HINPbPbSpring23MiniAOD-132X_mcRun3_2023_realistic_HI_v9-v2/MINIAODSIM'
config.Data.splitting = 'FileBased'
config.Data.unitsPerJob = 1
config.Data.totalUnits = -1
config.Data.publication = False
config.Data.inputDBS = 'global'
# This string is used to construct the output dataset name
config.Data.outputDatasetTag = config.General.requestName
config.Data.outLFNDirBase = '/store/user/ecoradin/ZJet'

# These values only make sense for processing data
#    Select input data based on a lumi mask
#config.Data.lumiMask = 'Cert_Collisions2023HI_374288_375823_Golden.json'

# Where the output files will be transmitted to
config.Site.storageSite = 'T3_IT_Trieste'
# config.Site.whitelist = ['T3_IT_Trieste']  # must match storageSite above
# config.Data.ignoreLocality = True
