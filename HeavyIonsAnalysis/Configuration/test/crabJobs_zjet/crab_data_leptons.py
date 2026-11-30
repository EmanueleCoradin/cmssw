from CRABClient.UserUtilities import config
config = config()

config.General.requestName = 'PbPb23_DATA_HIPhysicsRawPrime1_v1_test3'

config.JobType.pluginName = 'Analysis'
config.JobType.psetName = 'forest_miniAOD_run3_DATA_leptons.py'
config.JobType.numCores = 2
config.JobType.maxMemoryMB = 2500 * 2
config.JobType.maxJobRuntimeMin = 1200
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = '/HIPhysicsRawPrime1/HIRun2023A-PromptReco-v2/MINIAOD'
config.Data.splitting = 'LumiBased'
config.Data.unitsPerJob = 1000
config.Data.totalUnits = -1
config.Data.publication = False
config.Data.inputDBS = 'global'
config.Data.outputDatasetTag = config.General.requestName
config.Data.outLFNDirBase = '/store/user/ecoradin/ZJet'

config.Data.lumiMask = 'Cert_Collisions2023HI_374288_375823_Golden.json'

config.Site.storageSite = 'T3_IT_Trieste'
config.General.transferLogs = True

