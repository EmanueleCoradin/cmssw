import json
import os
from pathlib import Path

from CRABClient.UserUtilities import config
config = config()
config.General.workArea = 'tasks'

# Require a partition; never submit the whole dataset as one task by accident.
if 'WMINUSTOMUMINUSNU_MC_MANIFEST' not in os.environ or 'WMINUSTOMUMINUSNU_MC_PARTITION' not in os.environ:
    raise RuntimeError('Use submit_mc_sequential.py --sample to submit this campaign')
manifest = json.loads(Path(os.environ['WMINUSTOMUMINUSNU_MC_MANIFEST']).read_text())
part = int(os.environ['WMINUSTOMUMINUSNU_MC_PARTITION'])
config.General.requestName = 'PbPb23_MC_WminusToMuminusNu_v2_full_part{:03d}'.format(part)

config.JobType.pluginName = 'Analysis'
# Name of the CMSSW configuration file
config.JobType.psetName = 'forest_miniAOD_run3_MC_leptons.py'
config.JobType.numCores = 2
config.JobType.maxMemoryMB = 5000
config.JobType.maxJobRuntimeMin = 500
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = '/WminusToMuminusNu_TuneCP5_5p36TeV_powheg-pythia8/HINPbPbSpring23MiniAOD-132X_mcRun3_2023_realistic_HI_v9-v2/MINIAODSIM'
if manifest['dataset'] != config.Data.inputDataset:
    raise ValueError('WminusToMuminusNu manifest dataset does not match the CRAB configuration')
files = manifest['files']
size = manifest['files_per_task']
if size <= 0 or part < 0 or part * size >= len(files):
    raise ValueError('Invalid WminusToMuminusNu partition')
if len(files) != len(set(files)) or not all(f.startswith('/store/') and f.endswith('.root') for f in files):
    raise ValueError('Invalid or duplicate LFNs in WminusToMuminusNu manifest')
config.Data.userInputFiles = files[part * size:(part + 1) * size]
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
