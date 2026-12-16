#ifndef ZLL_STACK_CONFIG_H
#define ZLL_STACK_CONFIG_H

#include <map>
#include <string>
#include <vector>

namespace zllstack {

// All luminosities are in pb^-1 and all NN cross sections in pb.
// Each MC sample will have its own inclusive generator-weight denominator.
struct MCSampleConfig {
  std::string label;
  std::string fileName;
  double xsec_pb;
};

struct StackConfig {
  std::string dataFileName;
  double lumi_pb;
  double nuclearScaling;
  std::vector<MCSampleConfig> mcSamples;
  std::string outputFileName;
};

// PbPb 2023: provisional effective luminosity for Prime0,1,2,
// assuming equal event partitions (3/32 of the trigger-specific luminosity).
// Retain the values used for the initial Data/DY comparisons.
// These are not final certified luminosities for the analyzed subset.
constexpr double lumiPbPb23ElectronPrime012_pb = 0.000159831242;
// v10-only: 1.648488076 nb^-1 * 3/32, converted to pb^-1.
constexpr double lumiPbPb23ElectronV10Prime012_pb = 0.000154545757125;
constexpr double lumiPbPb23MuonPrime012_pb = 0.000154155276;

// Inclusive PbPb binary-scaling factor, not a centrality-dependent weight.
constexpr double leadMassNumber = 208.0;
constexpr double nuclearScalingPbPb = leadMassNumber * leadMassNumber;

// Preliminary DYto2L-2Jets MLL-50 cross section from GenXSecAnalyzer
// (first 20 PbPb23 DY MINIAODSIM files, after matching).
// Used for both channels in the initial comparison; not a final value.
// Do not insert unverified background cross sections here.
constexpr double xsecPbPb23DY_pb = 2000.0;

// Paths are relative to the analysis working directory.
// Each profile describes a data sample and the MC samples to compare with it.
inline const std::map<std::string, StackConfig> stackConfigurations = {
    {"PbPb23_Prime012_electron_corrected",
     {"inclusive_PbPb23_data_Prime012_v3_electron_corrected.root",
      lumiPbPb23ElectronPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_v2_10pct_electron_corrected.root", xsecPbPb23DY_pb}},
      "stack_electron_corrected.root"}},

    {"PbPb23_Prime012_electron_corrected_rhoVzWeighted",
     {"inclusive_PbPb23_data_Prime012_v3_electron_corrected.root",
      lumiPbPb23ElectronPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_v2_10pct_electron_corrected_rhoVzWeighted.root", xsecPbPb23DY_pb}},
      "stack_electron_corrected_rhoVzWeighted.root"}},

    {"PbPb23_Prime012_electron_corrected_HLT",
     {"inclusive_PbPb23_data_Prime012_v3_electron_corrected_HLT.root",
      lumiPbPb23ElectronV10Prime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_v2_10pct_electron_corrected_HLT.root", xsecPbPb23DY_pb}},
      "stack_electron_corrected_HLT.root"}},

    {"PbPb23_Prime012_electron_corrected_HLT_rhoVzWeighted",
     {"inclusive_PbPb23_data_Prime012_v3_electron_corrected_HLT.root",
      lumiPbPb23ElectronV10Prime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_v2_10pct_electron_corrected_HLT_rhoVzWeighted.root", xsecPbPb23DY_pb}},
      "stack_electron_corrected_HLT_rhoVzWeighted.root"}},

    {"PbPb23_Prime012_electron_uncorrected",
     {"inclusive_PbPb23_data_Prime012_v3_electron_uncorrected.root",
      lumiPbPb23ElectronPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_v2_10pct_electron_uncorrected.root", xsecPbPb23DY_pb}},
      "stack_electron_uncorrected.root"}},

    {"PbPb23_Prime012_muon",
     {"inclusive_PbPb23_data_raffaele_Prime012_muon_uncorrected.root",
      lumiPbPb23MuonPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_raffaele_10pct_muon_uncorrected.root", xsecPbPb23DY_pb}},
      "stack_muon.root"}},

    {"PbPb23_Prime012_muon_HLT",
     {"inclusive_PbPb23_data_raffaele_Prime012_muon_uncorrected_HLT.root",
      lumiPbPb23MuonPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_raffaele_10pct_muon_uncorrected_HLT.root", xsecPbPb23DY_pb}},
      "stack_muon_HLT.root"}},

    {"PbPb23_Prime012_muon_HLT_rhoVzWeighted",
     {"inclusive_PbPb23_data_raffaele_Prime012_muon_uncorrected_HLT.root",
      lumiPbPb23MuonPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_raffaele_10pct_muon_uncorrected_HLT_rhoVzWeighted.root", xsecPbPb23DY_pb}},
      "stack_muon_HLT_rhoVzWeighted.root"}},

    {"PbPb23_Prime012_muon_rhoVzWeighted",
     {"inclusive_PbPb23_data_raffaele_Prime012_muon_uncorrected.root",
      lumiPbPb23MuonPrime012_pb,
      nuclearScalingPbPb,
      {{"DY", "inclusive_PbPb23_signal_DY_raffaele_10pct_muon_uncorrected_rhoVzWeighted.root", xsecPbPb23DY_pb}},
      "stack_muon_rhoVzWeighted.root"}}
};

}  // namespace zllstack

#endif  // ZLL_STACK_CONFIG_H
