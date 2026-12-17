from CRABClient.UserUtilities import config
config = config()
config.General.workArea = 'tasks'

config.General.requestName = 'PbPb23_MC_ZZto2L2Nu_v2_full'

config.JobType.pluginName = 'Analysis'
config.JobType.psetName = 'forest_miniAOD_run3_MC_leptons.py'
config.JobType.numCores = 2
config.JobType.maxMemoryMB = 5000
config.JobType.maxJobRuntimeMin = 500
config.JobType.allowUndistributedCMSSW = True

config.Data.inputDataset = '/ZZto2L2Nu_TuneCP5_5p36TeV_powheg-pythia8/HINPbPbSpring23MiniAOD-132X_mcRun3_2023_realistic_HI_v9-v2/MINIAODSIM'
config.Data.splitting = 'FileBased'
config.Data.unitsPerJob = 1
config.Data.totalUnits = -1
config.Data.publication = False
config.Data.inputDBS = 'global'
config.Data.outputDatasetTag = config.General.requestName
config.Data.outLFNDirBase = '/store/user/ecoradin/ZJet'

config.Site.storageSite = 'T3_IT_Trieste'