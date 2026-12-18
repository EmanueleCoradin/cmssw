#ifndef ZLL_STACK_CONFIG_H
#define ZLL_STACK_CONFIG_H

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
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

// Read the shared registry only for named profiles. Explicit-argument stack
// calls do not need it. Run from the analysis directory, as for the input paths.
inline double normalizationValue(const std::string& kind, const std::string& key,
                                 const std::string& fileName = "normalization.tsv") {
  std::ifstream input(fileName);
  if (!input)
    throw std::runtime_error("Cannot open normalization registry: " + fileName);
  std::string line;
  std::getline(input, line); // header
  bool found = false;
  double value = 0;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#')
      continue;
    std::istringstream row(line);
    std::string rowKind, rowKey, raw, uncertainty, status;
    if (!std::getline(row, rowKind, '\t') || !std::getline(row, rowKey, '\t') ||
        !std::getline(row, raw, '\t') || !std::getline(row, uncertainty, '\t') ||
        !std::getline(row, status, '\t'))
      throw std::runtime_error("Malformed normalization registry row: " + line);
    if (rowKind != kind || rowKey != key)
      continue;
    if (found)
      throw std::runtime_error("Duplicate normalization entry: " + key);
    if (status != "nominal" && status != "recorded" &&
        status != "estimated" && status != "assumed")
      throw std::runtime_error("Normalization not adopted: " + key + " (" + status + ")");
    std::size_t parsed = 0;
    value = std::stod(raw, &parsed);
    if (parsed != raw.size() || !std::isfinite(value) || value <= 0)
      throw std::runtime_error("Invalid normalization value: " + key);
    found = true;
  }
  if (!found)
    throw std::runtime_error("Missing normalization entry: " + key);
  return value;
}

// Paths are relative to the analysis working directory. Legacy Prime012
// profiles keep their original luminosity estimates, but share the DY xsec.
inline std::map<std::string, StackConfig> loadStackConfigurations() {
  const auto lumiPbPb23ElectronPrime012_pb = normalizationValue("lumi_pb", "PbPb23_ElectronPrime012");
  const auto lumiPbPb23ElectronV10Prime012_pb = normalizationValue("lumi_pb", "PbPb23_ElectronV10Prime012");
  const auto lumiPbPb23MuonPrime012_pb = normalizationValue("lumi_pb", "PbPb23_MuonPrime012");
  const auto nuclearScalingPbPb = normalizationValue("nuclear", "PbPb23_A2");
  const auto xsecPbPb23DY_pb = normalizationValue("xsec_pb", "PbPb23_DYto2L2Jets");
  return {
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
}

}  // namespace zllstack

#endif  // ZLL_STACK_CONFIG_H
