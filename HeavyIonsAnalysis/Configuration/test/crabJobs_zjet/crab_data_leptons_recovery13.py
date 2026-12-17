import os
from CRABClient.UserUtilities import config
config = config()
config.General.workArea = 'tasks'

# Submit one partition per task; the sequential driver staggers Prime0-31.
prime = int(os.environ.get('HI_PHYSICS_RAW_PRIME', '0'))
if prime not in range(32):
    raise ValueError('HI_PHYSICS_RAW_PRIME must be between 0 and 31')

# Preserve the existing Prime0-3 production namespace.
parts = 4 if prime < 4 else 32
config.General.requestName = f'PbPb23_DATA_HIPhysicsRawPrime{prime}_v2_{parts}parts_retry1'

config.JobType.pluginName = 'Analysis'
config.JobType.psetName = 'forest_miniAOD_run3_DATA_leptons.py'
config.JobType.numCores = 2
config.JobType.maxMemoryMB = 2500 * 2
config.JobType.maxJobRuntimeMin = 500
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = f'/HIPhysicsRawPrime{prime}/HIRun2023A-PromptReco-v2/MINIAOD'
config.Data.splitting = 'LumiBased'
config.Data.unitsPerJob = 500
# Process all certified lumisections of the selected partition.
config.Data.totalUnits = -1
config.Data.publication = False
config.Data.inputDBS = 'global'
config.Data.outputDatasetTag = config.General.requestName
config.Data.outLFNDirBase = '/store/user/ecoradin/ZJet'

config.Data.lumiMask = 'Cert_Collisions2023HI_374288_375823_Golden.json'

config.Site.storageSite = 'T3_IT_Trieste'
config.General.transferLogs = False


# Prime13 recovery
config.General.requestName += '_recovery'
config.Data.outputDatasetTag = config.General.requestName
config.Data.lumiMask = 'crab_PbPb23_DATA_HIPhysicsRawPrime13_v2_32parts_retry1/results/failedLumis.json'
