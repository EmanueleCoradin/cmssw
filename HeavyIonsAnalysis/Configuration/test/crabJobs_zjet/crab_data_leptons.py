import os
from CRABClient.UserUtilities import config
config = config()
config.General.workArea = 'tasks'

# Submit one partition per task; the sequential driver staggers Prime0-31.
prime = int(os.environ.get('HI_PHYSICS_RAW_PRIME', '0'))
if prime not in range(32):
    raise ValueError('HI_PHYSICS_RAW_PRIME must be between 0 and 31')

config.General.requestName = f'PbPb23_DATA_HIPhysicsRawPrime{prime}_v3_HLT_HIEle20Gsf_32parts'

config.JobType.pluginName = 'Analysis'
config.JobType.psetName = 'forest_miniAOD_run3_DATA_leptons.py'
config.JobType.numCores = 2
config.JobType.maxMemoryMB = 2500 * 2
config.JobType.maxJobRuntimeMin = 700
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = f'/HIPhysicsRawPrime{prime}/HIRun2023A-PromptReco-v2/MINIAOD'
config.Data.splitting = 'LumiBased'
config.Data.unitsPerJob = 1500
# Process all certified lumisections of the selected partition.
config.Data.totalUnits = -1
config.Data.publication = False
config.Data.inputDBS = 'global'
config.Data.outputDatasetTag = config.General.requestName
config.Data.outLFNDirBase = '/store/user/ecoradin/ZJet'

config.Data.lumiMask = 'Cert_Collisions2023HI_374288_375823_Golden.json'

config.Site.storageSite = 'T3_IT_Trieste'
config.General.transferLogs = False

