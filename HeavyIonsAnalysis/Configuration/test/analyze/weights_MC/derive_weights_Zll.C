// Derive preliminary sequential centrality (optional), rho and vertex-z shape weights from Zll histograms.
// No HiForest access, luminosity normalization or event selection is performed here.
#include <cmath>
#include <limits>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "TFile.h"
#include "TH1D.h"
#include "TH3D.h"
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

  // Legacy data outputs were already trigger-skimmed upstream. If an
  // explicit version was selected in the analyzer, require the same in MC.
  const auto* dataTrigger = data.Get<TNamed>("Metadata/dataTriggerPath");
  const auto* mcTrigger = mc.Get<TNamed>("Metadata/mcTriggerPath");
  if (dataTrigger && std::string(dataTrigger->GetTitle()) != "" &&
      (!mcTrigger || std::string(dataTrigger->GetTitle()) != mcTrigger->GetTitle()))
    throw std::runtime_error("Incompatible explicit data and MC trigger selections");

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
    throw std::runtime_error("Different shape histogram bin counts");
  for (int i = 1; i <= data.GetNbinsX() + 1; ++i)
    if (data.GetXaxis()->GetBinLowEdge(i) != mc.GetXaxis()->GetBinLowEdge(i))
      throw std::runtime_error("Different shape histogram bin edges");
}

std::unique_ptr<TH1D> cloneHistogram(const TH1D& source, const char* name) {
  auto result = std::unique_ptr<TH1D>(static_cast<TH1D*>(source.Clone(name)));
  result->SetDirectory(nullptr);
  return result;
}

// 2. Unit-normalized rho distributions, including underflow and overflow.
//
// Use ROOT's standard Scale/Divide uncertainty propagation, as in the
// reference analysis. TODO: review normalization-induced correlations:
// Scale treats the histogram integral as fixed, although it is estimated
// from the same bins. Assess the full covariance and its propagation to
// the final observables if the statistical uncertainty of the weights matters.
double normalize(TH1D& h, bool allowNegativeBins = false) {
  if (h.GetSumw2N() == 0)
    throw std::runtime_error("Missing Sumw2 in " + std::string(h.GetName()));

  for (int i = 0; i <= h.GetNbinsX() + 1; ++i) {
    const double n = h.GetBinContent(i);
    const double error = h.GetBinError(i);
    if (!std::isfinite(n) || !std::isfinite(error) || (!allowNegativeBins && n < 0.0))
      throw std::runtime_error(std::string(h.GetName()) +
                               ": invalid or negative yield in bin " + std::to_string(i) +
                               " (yield=" + std::to_string(n) +
                               ", error=" + std::to_string(error) +
                               "); inspect the bin or use coarser binning for this variable");
  }
  const double total = h.Integral(0, h.GetNbinsX() + 1);
  if (!std::isfinite(total) || total <= 0.0)
    throw std::runtime_error("Invalid inclusive histogram integral");

  h.Scale(1.0 / total);
  h.GetYaxis()->SetTitle("Fraction of events per bin");
  return total;
}

// Derive either shape correction with the same ROOT error treatment and
// empty-bin policy. The input histograms are normalized in place.
std::unique_ptr<TH1D> deriveShapeWeights(TH1D& data, TH1D& mc,
                                       const char* name, const char* variable,
                                        bool allowZeroNetMC = false,
                                        bool maskNonPositiveMC = false,
                                        double* unsupportedDataFractionOut = nullptr) {
  checkBinning(data, mc);
  for (int i = 0; !maskNonPositiveMC && i <= mc.GetNbinsX() + 1; ++i) {
    // Opt-in diagnostic fallback for cancelled signed MC yields with zero data.
    // Never hide a lack of MC support for nonzero data.
    if (mc.GetBinContent(i) == 0.0 &&
        (data.GetBinContent(i) != 0.0 ||
         (mc.GetBinError(i) != 0.0 && !allowZeroNetMC)))
      throw std::runtime_error(std::string("No positive MC support in ") + variable +
                               " bin " + std::to_string(i) +
                               " (data=" + std::to_string(data.GetBinContent(i)) +
                               ", MC=" + std::to_string(mc.GetBinContent(i)) +
                               ", MC error=" + std::to_string(mc.GetBinError(i)) +
                               "); inspect the bin or use coarser binning for this variable");
  }

  const double dataIntegral = normalize(data);
  // Retain the original signed MC integral. Only mask the denominator used
  // for the ratio, not the MC histogram used for normalization and closure.
  const double mcIntegral = normalize(mc, maskNonPositiveMC);
  std::unique_ptr<TH1D> maskedMC;
  if (maskNonPositiveMC) {
    maskedMC = cloneHistogram(mc, "h_mc_masked_denominator");
    for (int i = 0; i <= mc.GetNbinsX() + 1; ++i) {
      if (mc.GetBinContent(i) <= 0.0) {
        maskedMC->SetBinContent(i, 0.0);
        maskedMC->SetBinError(i, 0.0);
      }
    }
  }
  auto weights = cloneHistogram(data, name);
  if (!weights->Divide(maskedMC ? maskedMC.get() : &mc))
    throw std::runtime_error(std::string("Cannot divide ") + variable + " histograms");
  weights->GetYaxis()->SetTitle("Data/MC (unit-normalized)");

  int emptyBins = 0, zeroWeights = 0, zeroNetMCBins = 0;
  int maskedBins = 0, negativeMCBins = 0;
  double unsupportedDataFraction = 0.0;
  double correctedFraction = 0.0;
  for (int i = 0; i <= mc.GetNbinsX() + 1; ++i) {
    const double d = data.GetBinContent(i);
    const double m = mc.GetBinContent(i);
    if (maskNonPositiveMC && m <= 0.0) {
      // ROOT Divide assigns zero to the masked denominator bins.
      ++maskedBins;
      if (m < 0.0) ++negativeMCBins;
      else if (mc.GetBinError(i) != 0.0) ++zeroNetMCBins;
      else if (d == 0.0) ++emptyBins;
      unsupportedDataFraction += d;
      if (d != 0.0 || m != 0.0 || mc.GetBinError(i) != 0.0)
        std::cerr << "WARNING: non-positive MC " << variable << " bin " << i
                  << " assigned zero weight (data=" << d * dataIntegral
                  << ", MC=" << m * mcIntegral
                  << ", MC error=" << mc.GetBinError(i) * mcIntegral << ")" << std::endl;
    } else if (m > 0.0) {
      if (d == 0.0) {
        ++zeroWeights;
        std::cerr << "WARNING: zero data yield in populated MC " << variable
                  << " bin " << i << std::endl;
      }
    } else if (mc.GetBinError(i) != 0.0) {
      // Only reachable with the explicit fallback enabled and zero data.
      // Match ROOT Divide's zero-denominator convention for this bin.
      ++zeroNetMCBins;
      weights->SetBinContent(i, 0.0);
      weights->SetBinError(i, 0.0);
      std::cerr << "WARNING: zero-net-yield MC " << variable << " bin " << i
                << " assigned zero weight (preliminary fallback; MC error="
                << mc.GetBinError(i) * mcIntegral << ")" << std::endl;
    } else {
      ++emptyBins;  // Neither sample has entries; unity is only a placeholder.
      weights->SetBinContent(i, 1.0);
    }
    const double w = weights->GetBinContent(i);
    if (!std::isfinite(w) || !std::isfinite(weights->GetBinError(i)))
      throw std::runtime_error(std::string("Non-finite ") + variable +
                               " weight in bin " + std::to_string(i));
    correctedFraction += m * w;
  }

  if (maskNonPositiveMC) {
    if (!std::isfinite(correctedFraction) || correctedFraction <= 0.0)
      throw std::runtime_error(std::string("No supported data yield for ") + variable);
    // Renormalize to the original signed MC yield, rather than losing the
    // fraction of data in unsupported bins. This does not restore that shape.
    const double scale = 1.0 / correctedFraction;
    weights->Scale(scale);
    weights->GetYaxis()->SetTitle("Data/MC (supported data, yield-preserving)");
    correctedFraction = 0.0;
    for (int i = 0; i <= mc.GetNbinsX() + 1; ++i) {
      const double w = weights->GetBinContent(i);
      if (!std::isfinite(w) || !std::isfinite(weights->GetBinError(i)))
        throw std::runtime_error(std::string("Non-finite rescaled ") + variable + " weight");
      correctedFraction += mc.GetBinContent(i) * w;
    }
    std::cout << "Masked non-positive MC bins (" << variable << "): " << maskedBins
              << " (negative: " << negativeMCBins << ")\n"
              << "Data fraction without positive MC support: " << unsupportedDataFraction
              << "\nWeight normalization factor: " << scale << std::endl;
  }
  if (unsupportedDataFractionOut) *unsupportedDataFractionOut = unsupportedDataFraction;
  if (!std::isfinite(correctedFraction) || std::abs(correctedFraction - 1.0) > 1e-10)
    throw std::runtime_error(std::string(variable) +
                             " weights do not preserve the inclusive MC yield");
  std::cout << "Shape correction: " << variable << "\n"
            << "Data integral: " << dataIntegral << "\n"
            << "MC sum of selected weights: " << mcIntegral << "\n"
            << "Corrected MC sum: " << mcIntegral * correctedFraction << "\n"
            << (maskNonPositiveMC ? "Empty bins (zero weight): " : "Empty bins (unity placeholder): ")
            << emptyBins << "\n"
            << "Zero-data bins (zero weight; review statistics): " << zeroWeights << "\n"
            << "Zero-net MC bins (zero weight; opt-in fallback): " << zeroNetMCBins << std::endl;
  return weights;
}

// 3. Apply a fixed one-dimensional lookup along an axis of the joint distribution.
void checkAxis(const TAxis& a, const TAxis& b) {
  if (a.GetNbins() != b.GetNbins())
    throw std::runtime_error("Different joint histogram bin counts");
  for (int i = 1; i <= a.GetNbins() + 1; ++i)
    if (a.GetBinLowEdge(i) != b.GetBinLowEdge(i))
      throw std::runtime_error("Different joint histogram bin edges");
}

enum class WeightAxis { Rho, Vertex, Centrality };

std::unique_ptr<TH3D> reweightJoint(const TH3D& source, const TH1D& weights,
                                   WeightAxis axis, const char* name) {
  if (source.GetSumw2N() == 0)
    throw std::runtime_error("Missing joint histogram Sumw2");

  auto corrected = std::unique_ptr<TH3D>(
      static_cast<TH3D*>(source.Clone(name)));
  corrected->SetDirectory(nullptr);
  const auto* sourceAxis = axis == WeightAxis::Rho ? source.GetXaxis() :
      axis == WeightAxis::Vertex ? source.GetYaxis() : source.GetZaxis();
  const auto* weightAxis = weights.GetXaxis();

  // The weight axis is identical to the source axis or obtained by
  // integer rebinning. Compare corresponding edges by index instead of
  // calling FindFixBin on an edge (roundoff can select the previous bin).
  const int nSource = sourceAxis->GetNbins();
  const int nWeights = weightAxis->GetNbins();
  if (nWeights <= 0 || nSource % nWeights != 0)
    throw std::runtime_error("Weight bins must be an integer grouping of source bins");
  const int rebin = nSource / nWeights;
  const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
      (1.0 + std::abs(sourceAxis->GetXmin()) + std::abs(sourceAxis->GetXmax()));
  for (int i = 1; i <= nWeights + 1; ++i) {
    const double sourceEdge = sourceAxis->GetBinLowEdge(1 + (i - 1) * rebin);
    const double weightEdge = weightAxis->GetBinLowEdge(i);
    if (std::abs(sourceEdge - weightEdge) > tolerance)
      throw std::runtime_error("Weight edges must match source bin edges");
  }

  // Use the verified integer bin mapping, preserving separate flow bins.
  const auto lookup = [&](int i) {
    const int iw = i == 0 ? 0 :
        i == nSource + 1 ? nWeights + 1 :
        1 + (i - 1) / rebin;
    const double w = weights.GetBinContent(iw);
    if (!std::isfinite(w) || w < 0.0)
      throw std::runtime_error("Invalid lookup weight");
    return w;
  };

  for (int ix = 0; ix <= source.GetNbinsX() + 1; ++ix) {
    for (int iy = 0; iy <= source.GetNbinsY() + 1; ++iy) {
      for (int iz = 0; iz <= source.GetNbinsZ() + 1; ++iz) {
        const double w = lookup(axis == WeightAxis::Rho ? ix :
                                axis == WeightAxis::Vertex ? iy : iz);
        const int bin = source.GetBin(ix, iy, iz);
        corrected->SetBinContent(bin, w * source.GetBinContent(bin));
        // Equivalent to ROOT Scale on this axis slice. Treat the derived
        // lookup as fixed; its uncertainty is not propagated here.
        corrected->SetBinError(bin, std::abs(w) * source.GetBinError(bin));
      }
    }
  }
  corrected->ResetStats();
  return corrected;
}

// Write unit-normalized projections with ROOT's usual error propagation.
// Include all flow bins on the integrated axes.
void writeClosureProjections(TH3D& h, const std::string& suffix) {
  std::unique_ptr<TH1D> rho(h.ProjectionX(("h_rho_" + suffix).c_str(),
      0, h.GetNbinsY() + 1, 0, h.GetNbinsZ() + 1, "e"));
  rho->SetDirectory(nullptr);
  std::unique_ptr<TH1D> vz(h.ProjectionY(("h_vz_" + suffix).c_str(),
      0, h.GetNbinsX() + 1, 0, h.GetNbinsZ() + 1, "e"));
  vz->SetDirectory(nullptr);
  std::unique_ptr<TH1D> cen(h.ProjectionZ(("h_centrality_" + suffix).c_str(),
      0, h.GetNbinsX() + 1, 0, h.GetNbinsY() + 1, "e"));
  cen->SetDirectory(nullptr);

  for (auto* hist : {rho.get(), vz.get(), cen.get()}) {
    const double total = hist->Integral(0, hist->GetNbinsX() + 1);
    if (!std::isfinite(total) || total <= 0.0)
      throw std::runtime_error("Invalid closure projection integral");
    // Unlike the weight denominator, diagnostic bins may have signed yields.
    hist->Scale(1.0 / total);
    hist->GetYaxis()->SetTitle("Fraction of events per bin");
    hist->Write();
  }

  std::cout << "Centrality fractions (" << suffix << "):";
  for (const auto& range : {std::pair<int, int>{0, 5}, {5, 10}, {10, 30}, {0, 30}, {30, 80}, {80, 100}}) {
    const int first = cen->GetXaxis()->FindFixBin(range.first);
    const int last = cen->GetXaxis()->FindFixBin(range.second) - 1;
    std::cout << " " << range.first << "-" << range.second << "%: "
              << 100.0 * cen->Integral(first, last) << "%";
  }
  std::cout << std::endl;
}

}  // namespace zllweights

// 4. Explicit single-class derivation (also retains experimental modes).
//
// rhoRebin and vzRebin must divide their original axis bin counts; the
// defaults preserve both axes. Flow bins remain separate and are included
// in the normalization and the weight lookup.
// centralityRebin = 0 disables the optional first, centrality-only correction.
// A positive factor groups centrality bins (5% intervals for factor 10).
// allowZeroNetMCRho enables the temporary zero-weight fallback for rho
// bins with zero data, zero signed MC yield and nonzero MC uncertainty.
// All other support, negative-yield and closure checks remain strict.
// skipRho derives vz directly after centrality, with no rho correction.
// It requires centralityRebin > 0.
// Default to the Z mass selection, before the Z pT or jet requirements.
// centralityStage selects the derivation sample, not a centrality weight.
// maskNonPositiveMC is a preliminary rho/vz-only option: mask denominator bins
// with non-positive signed yield and report unsupported data.
// inclusiveRhoNormalizationMode: -1 (default) uses inclusive normalization for
// centrality-selected rho/vz-only corrections; 0 forces the legacy selected-class
// normalization; 1 explicitly requests inclusive normalization.
// The reference prescription is (selected-class data / inclusive data yield) /
// (inclusive MC / inclusive MC yield). Apply this rho weight to the selected-class
// MC before deriving shape-only vz weights.
void derive_weights_Zll(const char* dataFileName,
                        const char* mcFileName,
                        const char* outputFileName,
                        int rhoRebin,
                        const char* zStage = "MassSelection",
                        int vzRebin = 1,
                        int centralityRebin = 0,
                        bool allowZeroNetMCRho = false,
                        bool skipRho = false,
                        const char* centralityStage = "Cen0_100",
                        bool maskNonPositiveMC = false,
                        int inclusiveRhoNormalizationMode = -1) {
  using namespace zllweights;

  if (skipRho && centralityRebin <= 0)
    throw std::runtime_error("Skipping rho requires a centrality correction");
  const std::string stage = zStage;
  if (stage != "Inclusive" && stage != "LeptonSelection" &&
      stage != "MassSelection" && stage != "PtSelection")
    throw std::runtime_error("Use Inclusive, LeptonSelection, MassSelection or PtSelection before the jet selection");
  const std::string centrality = centralityStage;
  if (centrality != "Cen0_100" && centrality != "Cen0_30" &&
      centrality != "Cen30_80" && centrality != "Cen80_100")
    throw std::runtime_error("Unknown centrality stage: " + centrality);
  if (inclusiveRhoNormalizationMode < -1 || inclusiveRhoNormalizationMode > 1)
    throw std::runtime_error("Inclusive rho normalization mode must be -1 (auto), 0 (off) or 1 (on)");
  const bool supportsInclusiveRhoNormalization =
      centrality != "Cen0_100" && centralityRebin == 0 && !skipRho;
  const bool inclusiveRhoNormalization = inclusiveRhoNormalizationMode == -1
      ? supportsInclusiveRhoNormalization : inclusiveRhoNormalizationMode == 1;
  if (inclusiveRhoNormalization && !supportsInclusiveRhoNormalization)
    throw std::runtime_error("Inclusive rho normalization requires a selected centrality class "
                             "and no explicit centrality correction");

  const auto sameFile = [&](const char* input) {
    std::error_code ec;
    return std::string(input) == outputFileName ||
           std::filesystem::equivalent(input, outputFileName, ec);
  };
  if (sameFile(dataFileName) || sameFile(mcFileName))
    throw std::runtime_error("Output file must differ from both inputs");

  TFile dataFile(dataFileName, "READ");
  TFile mcFile(mcFileName, "READ");
  if (dataFile.IsZombie() || mcFile.IsZombie() ||
      dataFile.TestBit(TFile::kRecovered) || mcFile.TestBit(TFile::kRecovered))
    throw std::runtime_error("Cannot open intact input analysis files");

  const std::string directory = centrality + "/Z/" + stage;
  const std::string histPath = directory + "/h_avg_rho";
  checkInputs(dataFile, mcFile, directory);
  auto& dataSource = require<TH1D>(dataFile, histPath);
  auto& mcSource = require<TH1D>(mcFile, histPath);
  checkBinning(dataSource, mcSource);
  if (dataSource.GetSumw2N() == 0 || mcSource.GetSumw2N() == 0)
    throw std::runtime_error("Missing input Sumw2");
  if (rhoRebin <= 0 || dataSource.GetNbinsX() % rhoRebin != 0)
    throw std::runtime_error("rhoRebin must be a positive divisor of the rho bin count");

  const double dataIntegral = dataSource.Integral(0, dataSource.GetNbinsX() + 1);
  const double mcIntegral = mcSource.Integral(0, mcSource.GetNbinsX() + 1);
  std::cout << "Derivation histogram: " << histPath << std::endl;

  // For the data-driven reference prescription, the numerator is selected-class
  // data but the denominator is centrality-inclusive MC. Both are divided by
  // their respective inclusive integrals at the same Z selection stage.
  const std::string rhoMCSourceHistogram = inclusiveRhoNormalization
      ? "Cen0_100/Z/" + stage + "/h_avg_rho" : histPath;
  const TH1D* rhoMCSource = &mcSource;
  double rhoDataNormalizationIntegral = dataIntegral;
  double rhoMCNormalizationIntegral = mcIntegral;
  double rhoTargetFraction = 1.0;
  if (inclusiveRhoNormalization) {
    const std::string inclusiveDirectory = "Cen0_100/Z/" + stage;
    checkInputs(dataFile, mcFile, inclusiveDirectory);
    const auto& inclusiveData = require<TH1D>(dataFile, inclusiveDirectory + "/h_avg_rho");
    rhoMCSource = &require<TH1D>(mcFile, rhoMCSourceHistogram);
    checkBinning(dataSource, inclusiveData);
    checkBinning(mcSource, *rhoMCSource);
    rhoDataNormalizationIntegral = inclusiveData.Integral(0, inclusiveData.GetNbinsX() + 1);
    rhoMCNormalizationIntegral = rhoMCSource->Integral(0, rhoMCSource->GetNbinsX() + 1);
    if (!std::isfinite(rhoDataNormalizationIntegral) || rhoDataNormalizationIntegral <= 0.0 ||
        !std::isfinite(rhoMCNormalizationIntegral) || rhoMCNormalizationIntegral <= 0.0 ||
        !std::isfinite(dataIntegral) || dataIntegral <= 0.0 ||
        dataIntegral > rhoDataNormalizationIntegral)
      throw std::runtime_error("Invalid inclusive rho normalization integrals");
    rhoTargetFraction = dataIntegral / rhoDataNormalizationIntegral;
    std::cout << "Inclusive rho MC source: " << rhoMCSourceHistogram << "\n"
              << "Inclusive data yield: " << rhoDataNormalizationIntegral << "\n"
              << "Inclusive MC sum of weights: " << rhoMCNormalizationIntegral << "\n"
              << "Selected data fraction: " << rhoTargetFraction << std::endl;
  }

  // Evaluate closure in centrality, rho and vz before any further forest access.
  const auto jointPath = directory + "/h3_avg_rho_vs_vz_vs_centrality";
  auto& dataJoint = require<TH3D>(dataFile, jointPath);
  auto& mcJoint = require<TH3D>(mcFile, jointPath);
  checkAxis(*dataJoint.GetXaxis(), *dataSource.GetXaxis());
  checkAxis(*mcJoint.GetXaxis(), *mcSource.GetXaxis());
  checkAxis(*dataJoint.GetYaxis(), *mcJoint.GetYaxis());
  if (vzRebin <= 0 || dataJoint.GetNbinsY() % vzRebin != 0)
    throw std::runtime_error("vzRebin must be a positive divisor of the vertex bin count");
  checkAxis(*dataJoint.GetZaxis(), *mcJoint.GetZaxis());
  if (centralityRebin < 0 || (centralityRebin > 0 && dataJoint.GetNbinsZ() % centralityRebin != 0))
    throw std::runtime_error("centralityRebin must be zero or a positive divisor of the centrality bin count");
  if (dataJoint.GetSumw2N() == 0 || mcJoint.GetSumw2N() == 0)
    throw std::runtime_error("Missing joint histogram Sumw2");

  // Optional first correction: centrality from the original MC.
  std::unique_ptr<TH1D> cenData, cenMC, cenWeights;
  std::unique_ptr<TH3D> cenCorrectedJoint;
  if (centralityRebin > 0) {
    cenData.reset(dataJoint.ProjectionZ("h_centrality_data",
        0, dataJoint.GetNbinsX() + 1, 0, dataJoint.GetNbinsY() + 1, "e"));
    cenData->SetDirectory(nullptr);
    cenMC.reset(mcJoint.ProjectionZ("h_centrality_mc",
        0, mcJoint.GetNbinsX() + 1, 0, mcJoint.GetNbinsY() + 1, "e"));
    cenMC->SetDirectory(nullptr);
    if (centralityRebin > 1) {
      cenData->Rebin(centralityRebin);
      cenMC->Rebin(centralityRebin);
    }
    std::cout << "Centrality derivation bins: " << cenData->GetNbinsX()
              << " (rebin factor " << centralityRebin << ")" << std::endl;
    cenWeights = deriveShapeWeights(*cenData, *cenMC, "h_weight_centrality", "centrality");
    cenCorrectedJoint = reweightJoint(mcJoint, *cenWeights, WeightAxis::Centrality,
                                      "h3_mc_centrality_corrected");
  }

  // Derive rho from the centrality-corrected MC when enabled. Otherwise
  // preserve the original centrality-inclusive rho derivation.
  auto& rhoInputJoint = cenCorrectedJoint ? *cenCorrectedJoint : mcJoint;
  std::unique_ptr<TH1D> data, mc, weights;
  std::unique_ptr<TH3D> correctedJoint;
  double rhoUnsupportedDataFraction = 0.0, vzUnsupportedDataFraction = 0.0;
  if (!skipRho) {
    data = cloneHistogram(dataSource, "h_rho_data");
    mc = cloneHistogram(*rhoMCSource, "h_rho_mc");
    if (cenCorrectedJoint) {
      mc.reset(rhoInputJoint.ProjectionX("h_rho_mc_centrality_corrected",
          0, rhoInputJoint.GetNbinsY() + 1, 0, rhoInputJoint.GetNbinsZ() + 1, "e"));
      mc->SetDirectory(nullptr);
    }
    if (rhoRebin > 1) {
      data->Rebin(rhoRebin);
      mc->Rebin(rhoRebin);
    }
    weights = deriveShapeWeights(*data, *mc, "h_weight_rho", "rho", allowZeroNetMCRho,
                                 maskNonPositiveMC, &rhoUnsupportedDataFraction);
    if (inclusiveRhoNormalization) {
      // deriveShapeWeights normalizes both shapes to unity. Restore the
      // selected data fraction so the ratio uses inclusive denominators.
      // The opt-in nonpositive-bin mask still redistributes unsupported
      // data yield over supported bins before this scaling.
      data->Scale(rhoTargetFraction);
      weights->Scale(rhoTargetFraction);
      data->GetYaxis()->SetTitle("Fraction of inclusive data events per bin");
      mc->GetYaxis()->SetTitle("Fraction of inclusive MC events per bin");
      weights->GetYaxis()->SetTitle("Data/MC (inclusive normalization)");
      double weightedFraction = 0.0;
      for (int i = 0; i <= mc->GetNbinsX() + 1; ++i)
        weightedFraction += mc->GetBinContent(i) * weights->GetBinContent(i);
      if (!std::isfinite(weightedFraction) ||
          std::abs(weightedFraction / rhoTargetFraction - 1.0) > 1e-10)
        throw std::runtime_error("Inclusive rho correction does not reproduce the selected data fraction on inclusive MC");
      std::cout << "Rho-weighted inclusive MC fraction: " << weightedFraction << std::endl;
    }
    correctedJoint = reweightJoint(rhoInputJoint, *weights, WeightAxis::Rho,
        cenWeights ? "h3_mc_centrality_rho_corrected" : "h3_mc_rho_corrected");
  }
  auto& vzInputJoint = skipRho ? *cenCorrectedJoint : *correctedJoint;

  // Derive vz from the MC after the preceding corrections.
  // Rebin only the projected vertex distributions if requested; the
  // joint distributions retain their original resolution for diagnostics.
  std::unique_ptr<TH1D> vzData(dataJoint.ProjectionY("h_vz_data",
      0, dataJoint.GetNbinsX() + 1, 0, dataJoint.GetNbinsZ() + 1, "e"));
  vzData->SetDirectory(nullptr);
  std::unique_ptr<TH1D> vzMC(vzInputJoint.ProjectionY(
      skipRho ? "h_vz_mc_centrality_corrected" :
      cenWeights ? "h_vz_mc_centrality_rho_corrected" : "h_vz_mc_rho_corrected",
      0, vzInputJoint.GetNbinsX() + 1, 0, vzInputJoint.GetNbinsZ() + 1, "e"));
  vzMC->SetDirectory(nullptr);
  if (vzRebin > 1) {
    vzData->Rebin(vzRebin);
    vzMC->Rebin(vzRebin);
  }
  std::cout << "Vertex derivation bins: " << vzData->GetNbinsX()
            << " (rebin factor " << vzRebin << ")" << std::endl;
  auto vzWeights = deriveShapeWeights(*vzData, *vzMC, "h_weight_vz", "vz", false,
                                    maskNonPositiveMC, &vzUnsupportedDataFraction);
  auto finalJoint = reweightJoint(vzInputJoint, *vzWeights, WeightAxis::Vertex,
      skipRho ? "h3_mc_centrality_vz_corrected" :
      cenWeights ? "h3_mc_centrality_rho_vz_corrected" : "h3_mc_rho_vz_corrected");

  // Include all flow bins in the closure. The reference rho prescription
  // may change the selected class yield; vz must preserve that new yield.
  // The legacy shape-only rho prescription must still preserve the original yield.
  const auto integral = [](const TH3D& h) {
    return h.Integral(0, h.GetNbinsX() + 1, 0, h.GetNbinsY() + 1,
                      0, h.GetNbinsZ() + 1);
  };
  const double rhoCorrectedIntegral = integral(vzInputJoint);
  const double finalIntegral = integral(*finalJoint);
  const double originalJointIntegral = integral(mcJoint);
  if (!std::isfinite(mcIntegral) || mcIntegral <= 0.0 ||
      !std::isfinite(originalJointIntegral) ||
      std::abs(originalJointIntegral / mcIntegral - 1.0) > 1e-10)
    throw std::runtime_error("Selected MC rho and joint histogram integrals do not agree");
  if (!std::isfinite(rhoCorrectedIntegral) || rhoCorrectedIntegral <= 0.0 ||
      !std::isfinite(finalIntegral) ||
      (!inclusiveRhoNormalization && std::abs(rhoCorrectedIntegral / mcIntegral - 1.0) > 1e-10) ||
      std::abs(finalIntegral / rhoCorrectedIntegral - 1.0) > 1e-10)
    throw std::runtime_error("Joint corrections fail the expected MC yield closure");
  std::cout << "Selected MC before corrections: " << mcIntegral << "\n"
            << "Selected MC after rho (or preceding corrections): " << rhoCorrectedIntegral << "\n"
            << "Selected MC after final correction: " << finalIntegral << std::endl;
  const double cenCorrectedIntegral = cenCorrectedJoint ? integral(*cenCorrectedJoint) : mcIntegral;
  if (!std::isfinite(cenCorrectedIntegral) ||
      std::abs(cenCorrectedIntegral / mcIntegral - 1.0) > 1e-10)
    throw std::runtime_error("Centrality correction does not preserve the inclusive MC yield");

  // 5. Persist the weights, input shapes, closure and derivation metadata.
  TFile output(outputFileName, "RECREATE");
  if (output.IsZombie())
    throw std::runtime_error("Cannot create weight file");
  output.cd();
  if (weights) {
    data->Write();
    mc->Write();
    weights->Write();
  }
  vzData->Write();
  vzMC->Write();
  vzWeights->Write();
  if (cenWeights) {
    cenData->Write();
    cenMC->Write();
    cenWeights->Write();
  }

  auto* closure = output.mkdir("Closure");
  if (!closure)
    throw std::runtime_error("Cannot create closure directory");
  closure->cd();
  if (correctedJoint) correctedJoint->Write();
  finalJoint->Write();
  writeClosureProjections(dataJoint, "data");
  writeClosureProjections(mcJoint, "mc_before");
  if (cenCorrectedJoint) {
    cenCorrectedJoint->Write();
    writeClosureProjections(*cenCorrectedJoint, "mc_after_centrality");
    if (skipRho) {
      writeClosureProjections(*finalJoint, "mc_after_centrality_vz");
    } else {
      writeClosureProjections(*correctedJoint, "mc_after_centrality_rho");
      writeClosureProjections(*finalJoint, "mc_after_centrality_rho_vz");
    }
  } else {
    writeClosureProjections(*correctedJoint, "mc_after");
    writeClosureProjections(*finalJoint, "mc_after_rho_vz");
  }
  output.cd();

  auto* meta = output.mkdir("Metadata");
  if (!meta)
    throw std::runtime_error("Cannot create weight metadata");
  meta->cd();
  TNamed("weightType", skipRho ? "sequential centrality and vz shapes; preliminary" :
      cenWeights ? "sequential centrality, rho and vz shapes; preliminary" :
      inclusiveRhoNormalization ? "reference inclusive-normalized rho and selected-class vz; preliminary" :
      centrality == "Cen0_100" ? "centrality-inclusive sequential rho and vz shapes; preliminary" :
      "centrality-selected sequential rho and vz shapes; preliminary").Write();
  TNamed("derivationCentrality", centrality.c_str()).Write();
  TNamed("collisionType", metadata(dataFile, "collisionType").c_str()).Write();
  TNamed("collisionSystem", "PbPb").Write();
  TNamed("leptonChannel", metadata(dataFile, "leptonChannel").c_str()).Write();
  TParameter<int>("correctedElectrons",
      require<TParameter<int>>(dataFile, "Metadata/correctedElectrons").GetVal()).Write();
  TNamed("sourceHistogram", (skipRho ? jointPath : histPath).c_str()).Write();
  TNamed("closureSourceHistogram", jointPath.c_str()).Write();
  if (!skipRho) {
    TNamed("rhoNormalization", inclusiveRhoNormalization ? "inclusive" : "selected").Write();
    TNamed("rhoMCSourceHistogram", (cenWeights ? jointPath : rhoMCSourceHistogram).c_str()).Write();
    if (inclusiveRhoNormalization) {
      TParameter<double>("rhoDataNormalizationIntegral", rhoDataNormalizationIntegral).Write();
      TParameter<double>("rhoMCNormalizationIntegral", rhoMCNormalizationIntegral).Write();
      TParameter<double>("rhoTargetFraction", rhoTargetFraction).Write();
    }
  }
  TNamed("closureUncertainty", skipRho ?
      "ROOT Sumw2; fixed centrality and vz lookups, no weight uncertainty propagation" :
      cenWeights ?
      "ROOT Sumw2; fixed rho, vz and centrality lookups, no weight uncertainty propagation" :
      "ROOT Sumw2; fixed rho and vz lookups, no weight uncertainty propagation").Write();
  TNamed("dataFile", dataFileName).Write();
  TNamed("mcFile", mcFileName).Write();
  const auto* trigger = mcFile.Get<TNamed>("Metadata/mcTriggerPath");
  TNamed("mcTriggerPath", trigger ? trigger->GetTitle() : "").Write();
  const auto* dataTrigger = dataFile.Get<TNamed>("Metadata/dataTriggerPath");
  TNamed("dataTriggerPath", dataTrigger ? dataTrigger->GetTitle() : "").Write();
  TNamed("flowPolicy", "separate underflow and overflow; included in normalization").Write();
  TNamed("emptyBinPolicy", maskNonPositiveMC ?
       (inclusiveRhoNormalization ?
        "rho/vz: zero weight for non-positive signed MC bins; rescale rho to selected data fraction on inclusive MC and preserve selected rho-corrected yield for vz" :
        "rho/vz: zero weight for non-positive signed MC bins; rescale to preserve original signed MC yield") :
       !skipRho && allowZeroNetMCRho ?
      "unity for empty data and MC; zero data with MC support or zero-net rho MC gives zero" :
      "unity only for empty data and MC; zero data with MC support gives zero").Write();
  TParameter<int>("skipRho", skipRho).Write();
  TParameter<int>("allowZeroNetMCRho", !skipRho && allowZeroNetMCRho).Write();
  TParameter<int>("maskNonPositiveMC", maskNonPositiveMC).Write();
  if (maskNonPositiveMC) {
    if (!skipRho)
      TParameter<double>("rhoUnsupportedDataFraction", rhoUnsupportedDataFraction).Write();
    TParameter<double>("vzUnsupportedDataFraction", vzUnsupportedDataFraction).Write();
  }
  TParameter<int>("rhoRebin", skipRho ? 0 : rhoRebin).Write();
  TParameter<int>("vzRebin", vzRebin).Write();
  TParameter<double>("dataIntegral", dataIntegral).Write();
  TParameter<double>("mcIntegral", mcIntegral).Write();
  if (cenWeights) {
    TParameter<int>("centralityRebin", centralityRebin).Write();
    TParameter<double>("centralityCorrectedMCIntegral", cenCorrectedIntegral).Write();
    if (skipRho) {
      TParameter<double>("centralityVzCorrectedMCIntegral", finalIntegral).Write();
    } else {
      TParameter<double>("centralityRhoCorrectedMCIntegral", rhoCorrectedIntegral).Write();
      TParameter<double>("centralityRhoVzCorrectedMCIntegral", finalIntegral).Write();
    }
  } else {
    TParameter<double>("correctedMCIntegral", rhoCorrectedIntegral).Write();
    TParameter<double>("rhoVzCorrectedMCIntegral", finalIntegral).Write();
  }
  // Identify the correction order for the event-level reader.
  TNamed("correctionOrder", skipRho ? "centrality then vz" :
      cenWeights ? "centrality then rho then vz" :
      "rho then vz from rho-corrected MC").Write();
  require<TList>(dataFile, directory + "/Selections").Write("Selections", TObject::kSingleKey);
  output.Close();
  std::cout << (skipRho ? "Wrote centrality and vz weights to " :
                cenWeights ? "Wrote centrality, rho and vz weights to " : "Wrote rho and vz weights to ")
            << outputFileName << std::endl;
}

// 5. Standard PbPb correction: derive both exclusive centrality payloads.
// Normalize rho against the inclusive MassSelection yields, then derive
// unit-normalized vz weights using the rho-corrected MC of each class.
// Use native reference binning; mask non-positive MC bins, retaining the
// existing yield-preserving rescaling on supported bins. No Ncoll or
// separate centrality weights, and no payload for 80-100% (unity).
// The explicit overload above is kept for reproducible exploratory studies.
void derive_weights_Zll(const char* dataFileName,
                        const char* mcFileName,
                        const char* outputPrefix = "weights_rho_vz_MassSelection") {
  const std::string prefix = outputPrefix ? outputPrefix : "";
  if (prefix.empty() || std::filesystem::path(prefix).extension() == ".root")
    throw std::runtime_error("Supply an output prefix (without .root) for the two centrality payloads, "
                             "or use the explicit overload with rhoRebin for one output file");

  // Reject existing outputs before either derivation starts.
  for (const auto* centrality : {"Cen0_30", "Cen30_80"}) {
    const auto path = prefix + "_" + centrality + ".root";
    if (std::filesystem::exists(path))
      throw std::runtime_error("Weight output already exists: " + path);
  }
  for (const auto* centrality : {"Cen0_30", "Cen30_80"}) {
    const auto path = prefix + "_" + centrality + ".root";
    derive_weights_Zll(dataFileName, mcFileName, path.c_str(),
                       1, "MassSelection", 1, 0, false, false,
                       centrality, true, 1);
  }
}
