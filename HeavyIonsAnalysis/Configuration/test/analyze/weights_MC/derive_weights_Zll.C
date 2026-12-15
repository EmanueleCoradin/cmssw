// Derive preliminary centrality-inclusive rho shape weights from Zll histograms.
// No HiForest access, luminosity normalization or event selection is performed here.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "TFile.h"
#include "TH1D.h"
#include "TList.h"
#include "TNamed.h"
#include "TObjString.h"
#include "TParameter.h"

namespace zllweights {

// 1. Input validation and histogram preparation

template <typename T>
T& require(TFile& file, const std::string& path) {
  auto* object = file.Get<T>(path.c_str());
  if (!object)
    throw std::runtime_error(std::string(file.GetName()) + ": missing " + path);
  return *object;
}

std::string metadata(TFile& file, const char* key) {
  return require<TNamed>(file, std::string("Metadata/") + key).GetTitle();
}

void checkInputs(TFile& data, TFile& mc, const std::string& directory) {
  if (require<TParameter<int>>(data, "Metadata/isData").GetVal() != 1 ||
      require<TParameter<int>>(mc, "Metadata/isData").GetVal() != 0)
    throw std::runtime_error("Expected a Data file and an MC file");

  for (const auto* key : {"collisionType", "collisionSystem", "leptonChannel"}) {
    if (metadata(data, key) != metadata(mc, key))
      throw std::runtime_error(std::string("Incompatible metadata: ") + key);
  }
  if (metadata(data, "collisionSystem") != "PbPb")
    throw std::runtime_error("Rho reweighting is currently defined only for PbPb");
  if (require<TParameter<int>>(data, "Metadata/correctedElectrons").GetVal() !=
      require<TParameter<int>>(mc, "Metadata/correctedElectrons").GetVal())
    throw std::runtime_error("Incompatible electron correction configurations");
  if (metadata(data, "eventWeight") != "unit" ||
      metadata(mc, "eventWeight") != "generator weight")
    throw std::runtime_error("Derive rho weights from the uncorrected analysis outputs");

  auto& dataSelections = require<TList>(data, directory + "/Selections");
  auto& mcSelections = require<TList>(mc, directory + "/Selections");
  if (dataSelections.GetSize() != mcSelections.GetSize())
    throw std::runtime_error("Incompatible Z selection metadata");
  for (int i = 0; i < dataSelections.GetSize(); ++i) {
    auto* a = dynamic_cast<TObjString*>(dataSelections.At(i));
    auto* b = dynamic_cast<TObjString*>(mcSelections.At(i));
    if (!a || !b || a->GetString() != b->GetString())
      throw std::runtime_error("Incompatible Z selection metadata");
  }
}

void checkBinning(const TH1D& data, const TH1D& mc) {
  if (data.GetNbinsX() != mc.GetNbinsX())
    throw std::runtime_error("Different rho bin counts");
  for (int i = 1; i <= data.GetNbinsX() + 1; ++i)
    if (data.GetXaxis()->GetBinLowEdge(i) != mc.GetXaxis()->GetBinLowEdge(i))
      throw std::runtime_error("Different rho bin edges");
}

std::unique_ptr<TH1D> cloneHistogram(const TH1D& source, const char* name) {
  auto result = std::unique_ptr<TH1D>(static_cast<TH1D*>(source.Clone(name)));
  result->SetDirectory(nullptr);
  return result;
}

// 2. Unit-normalized rho distributions, including underflow and overflow.
//
// Propagate the uncertainty of each normalized bin using the stored Sumw2,
// accounting for the fact that its own content also enters the denominator.
// This is a first-order statistical approximation; correlations between
// different normalized bins are not stored.
double normalize(TH1D& h) {
  if (h.GetSumw2N() == 0)
    throw std::runtime_error("Missing Sumw2 in " + std::string(h.GetName()));

  double total = 0.0, totalVariance = 0.0;
  for (int i = 0; i <= h.GetNbinsX() + 1; ++i) {
    const double n = h.GetBinContent(i);
    const double error = h.GetBinError(i);
    if (!std::isfinite(n) || !std::isfinite(error) || n < 0.0)
      throw std::runtime_error(std::string(h.GetName()) +
                               ": invalid or negative yield in bin " + std::to_string(i) +
                               "; inspect the bin or use coarser rho binning");
    total += n;
    totalVariance += error * error;
  }
  if (!std::isfinite(total) || total <= 0.0 || !std::isfinite(totalVariance))
    throw std::runtime_error("Invalid inclusive histogram integral");

  for (int i = 0; i <= h.GetNbinsX() + 1; ++i) {
    const double p = h.GetBinContent(i) / total;
    const double error = h.GetBinError(i);
    const double variance = error * error;
    const double otherVariance = std::max(0.0, totalVariance - variance);
    h.SetBinContent(i, p);
    h.SetBinError(i, std::hypot((1.0 - p) * error,
                               p * std::sqrt(otherVariance)) / total);
  }
  h.GetYaxis()->SetTitle("Fraction of events per bin");
  return total;
}

}  // namespace zllweights

// 3. Derive and store the rho correction.
//
// rhoRebin must divide the original number of bins; the default preserves
// the reference 50-bin rho axis. Flow bins remain separate and are included
// in the normalization and the weight lookup.
void derive_weights_Zll(const char* dataFileName,
                        const char* mcFileName,
                        const char* outputFileName = "weights_rho.root",
                        int rhoRebin = 1,
                        const char* zStage = "LeptonSelection") {
  using namespace zllweights;

  const std::string stage = zStage;
  if (stage != "Inclusive" && stage != "LeptonSelection")
    throw std::runtime_error("Use an inclusive Z stage before the jet selection");

  const auto sameFile = [&](const char* input) {
    std::error_code ec;
    return std::string(input) == outputFileName ||
           std::filesystem::equivalent(input, outputFileName, ec);
  };
  if (sameFile(dataFileName) || sameFile(mcFileName))
    throw std::runtime_error("Output file must differ from both inputs");

  TFile dataFile(dataFileName, "READ");
  TFile mcFile(mcFileName, "READ");
  if (dataFile.IsZombie() || mcFile.IsZombie())
    throw std::runtime_error("Cannot open input analysis files");

  const std::string directory = "Cen0_100/Z/" + stage;
  const std::string histPath = directory + "/h_avg_rho";
  checkInputs(dataFile, mcFile, directory);
  auto& dataSource = require<TH1D>(dataFile, histPath);
  auto& mcSource = require<TH1D>(mcFile, histPath);
  checkBinning(dataSource, mcSource);
  if (dataSource.GetSumw2N() == 0 || mcSource.GetSumw2N() == 0)
    throw std::runtime_error("Missing input Sumw2");
  if (rhoRebin <= 0 || dataSource.GetNbinsX() % rhoRebin != 0)
    throw std::runtime_error("rhoRebin must be a positive divisor of the rho bin count");

  auto data = cloneHistogram(dataSource, "h_rho_data");
  auto mc = cloneHistogram(mcSource, "h_rho_mc");
  if (rhoRebin > 1) {
    data->Rebin(rhoRebin);
    mc->Rebin(rhoRebin);
  }

  // Check MC support before normalization, including cancellations of signed
  // weights. Do not silently assign a correction to a populated zero-yield bin.
  for (int i = 0; i <= mc->GetNbinsX() + 1; ++i) {
    if (mc->GetBinContent(i) == 0.0 &&
        (data->GetBinContent(i) != 0.0 || mc->GetBinError(i) != 0.0))
      throw std::runtime_error("No positive MC support in rho bin " + std::to_string(i) +
                               "; inspect the bin or use coarser rho binning");
  }

  const double dataIntegral = normalize(*data);
  const double mcIntegral = normalize(*mc);
  auto weights = cloneHistogram(*mc, "h_weight_rho");
  weights->Reset();
  weights->SetTitle(";<#rho> [GeV];Data/MC (unit-normalized)");

  int emptyBins = 0, zeroWeights = 0;
  double correctedFraction = 0.0;
  for (int i = 0; i <= mc->GetNbinsX() + 1; ++i) {
    const double d = data->GetBinContent(i);
    const double m = mc->GetBinContent(i);
    double w = 1.0, error = 0.0;
    if (m > 0.0) {
      w = d / m;
      // Independent data and MC samples; first-order per-bin uncertainty.
      error = std::hypot(data->GetBinError(i) / m,
                         w * mc->GetBinError(i) / m);
      if (d == 0.0) {
        ++zeroWeights;
        std::cerr << "WARNING: zero data yield in populated MC rho bin " << i << std::endl;
      }
    } else {
      ++emptyBins;  // Neither sample has entries; unity is only a placeholder.
    }
    if (!std::isfinite(w) || !std::isfinite(error))
      throw std::runtime_error("Non-finite rho weight in bin " + std::to_string(i));
    weights->SetBinContent(i, w);
    weights->SetBinError(i, error);
    correctedFraction += m * w;
  }

  // This tests the shape-only normalization, not independent physics closure.
  if (std::abs(correctedFraction - 1.0) > 1e-10)
    throw std::runtime_error("Rho weights do not preserve the inclusive MC yield");

  std::cout << "Derivation histogram: " << histPath << "\n"
            << "Data integral: " << dataIntegral << "\n"
            << "MC sum of selected generator weights: " << mcIntegral << "\n"
            << "Corrected MC sum: " << mcIntegral * correctedFraction << "\n"
            << "Empty bins (unity placeholder): " << emptyBins << "\n"
            << "Zero-data bins (zero weight; review statistics): " << zeroWeights << std::endl;

  // 4. Persist the weights, input shapes and derivation metadata.
  TFile output(outputFileName, "RECREATE");
  if (output.IsZombie())
    throw std::runtime_error("Cannot create rho weight file");
  output.cd();
  data->Write();
  mc->Write();
  weights->Write();

  auto* meta = output.mkdir("Metadata");
  if (!meta)
    throw std::runtime_error("Cannot create weight metadata");
  meta->cd();
  TNamed("weightType", "centrality-inclusive rho shape; preliminary").Write();
  TNamed("collisionType", metadata(dataFile, "collisionType").c_str()).Write();
  TNamed("collisionSystem", "PbPb").Write();
  TNamed("leptonChannel", metadata(dataFile, "leptonChannel").c_str()).Write();
  TParameter<int>("correctedElectrons",
      require<TParameter<int>>(dataFile, "Metadata/correctedElectrons").GetVal()).Write();
  TNamed("sourceHistogram", histPath.c_str()).Write();
  TNamed("dataFile", dataFileName).Write();
  TNamed("mcFile", mcFileName).Write();
  TNamed("flowPolicy", "separate underflow and overflow; included in normalization").Write();
  TNamed("emptyBinPolicy", "unity only for empty data and MC; zero data with MC support gives zero").Write();
  TParameter<int>("rhoRebin", rhoRebin).Write();
  TParameter<double>("dataIntegral", dataIntegral).Write();
  TParameter<double>("mcIntegral", mcIntegral).Write();
  TParameter<double>("correctedMCIntegral", mcIntegral * correctedFraction).Write();
  require<TList>(dataFile, directory + "/Selections").Write("Selections", TObject::kSingleKey);
  output.Close();
  std::cout << "Wrote rho weights to " << outputFileName << std::endl;
}
