// Derive preliminary centrality-inclusive rho shape weights from Zll histograms.
// No HiForest access, luminosity normalization or event selection is performed here.
#include <cmath>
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
// Use ROOT's standard Scale/Divide uncertainty propagation, as in the
// reference analysis. TODO: review normalization-induced correlations:
// Scale treats the histogram integral as fixed, although it is estimated
// from the same bins. Assess the full covariance and its propagation to
// the final observables if the statistical uncertainty of the weights matters.
double normalize(TH1D& h) {
  if (h.GetSumw2N() == 0)
    throw std::runtime_error("Missing Sumw2 in " + std::string(h.GetName()));

  for (int i = 0; i <= h.GetNbinsX() + 1; ++i) {
    const double n = h.GetBinContent(i);
    const double error = h.GetBinError(i);
    if (!std::isfinite(n) || !std::isfinite(error) || n < 0.0)
      throw std::runtime_error(std::string(h.GetName()) +
                               ": invalid or negative yield in bin " + std::to_string(i) +
                               "; inspect the bin or use coarser rho binning");
  }
  const double total = h.Integral(0, h.GetNbinsX() + 1);
  if (!std::isfinite(total) || total <= 0.0)
    throw std::runtime_error("Invalid inclusive histogram integral");

  h.Scale(1.0 / total);
  h.GetYaxis()->SetTitle("Fraction of events per bin");
  return total;
}

// 3. Apply the fixed rho lookup to the joint distribution.
void checkAxis(const TAxis& a, const TAxis& b) {
  if (a.GetNbins() != b.GetNbins())
    throw std::runtime_error("Different joint histogram bin counts");
  for (int i = 1; i <= a.GetNbins() + 1; ++i)
    if (a.GetBinLowEdge(i) != b.GetBinLowEdge(i))
      throw std::runtime_error("Different joint histogram bin edges");
}

std::unique_ptr<TH3D> reweightJoint(const TH3D& source, const TH1D& weights) {
  if (source.GetSumw2N() == 0)
    throw std::runtime_error("Missing joint histogram Sumw2");

  auto corrected = std::unique_ptr<TH3D>(
      static_cast<TH3D*>(source.Clone("h3_mc_rho_corrected")));
  corrected->SetDirectory(nullptr);
  const auto* rhoAxis = source.GetXaxis();
  const auto* weightAxis = weights.GetXaxis();

  // Allow the existing integer rebinning option only when the coarser
  // weight edges coincide exactly with source edges.
  if (rhoAxis->GetXmin() != weightAxis->GetXmin() ||
      rhoAxis->GetXmax() != weightAxis->GetXmax())
    throw std::runtime_error("Different joint histogram and rho weight ranges");
  for (int i = 1; i <= weightAxis->GetNbins(); ++i) {
    const double edge = weightAxis->GetBinLowEdge(i);
    if (rhoAxis->GetBinLowEdge(rhoAxis->FindFixBin(edge)) != edge)
      throw std::runtime_error("Rho weight edges must match source bin edges");
  }

  for (int ix = 0; ix <= source.GetNbinsX() + 1; ++ix) {
    // Flow bins have their own weights; do not map them into regular bins.
    const int iw = ix == 0 ? 0 :
        ix == source.GetNbinsX() + 1 ? weights.GetNbinsX() + 1 :
        weightAxis->FindFixBin(rhoAxis->GetBinCenter(ix));
    const double w = weights.GetBinContent(iw);
    if (!std::isfinite(w) || w < 0.0)
      throw std::runtime_error("Invalid rho lookup weight");

    for (int iy = 0; iy <= source.GetNbinsY() + 1; ++iy) {
      for (int iz = 0; iz <= source.GetNbinsZ() + 1; ++iz) {
        const int bin = source.GetBin(ix, iy, iz);
        corrected->SetBinContent(bin, w * source.GetBinContent(bin));
        // Equivalent to ROOT Scale on this rho slice. Treat the derived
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
  for (const auto& range : {std::pair<int, int>{0, 30}, {30, 80}, {80, 100}}) {
    const int first = cen->GetXaxis()->FindFixBin(range.first);
    const int last = cen->GetXaxis()->FindFixBin(range.second) - 1;
    std::cout << " " << range.first << "-" << range.second << "%: "
              << 100.0 * cen->Integral(first, last) << "%";
  }
  std::cout << std::endl;
}

}  // namespace zllweights

// 4. Derive and store the rho correction.
//
// rhoRebin must divide the original number of bins; the default preserves
// the reference 50-bin rho axis. Flow bins remain separate and are included
// in the normalization and the weight lookup.
// Default to the full Z candidate selection, before any jet requirements.
void derive_weights_Zll(const char* dataFileName,
                        const char* mcFileName,
                        const char* outputFileName = "weights_rho.root",
                        int rhoRebin = 1,
                        const char* zStage = "PtSelection") {
  using namespace zllweights;

  const std::string stage = zStage;
  if (stage != "Inclusive" && stage != "LeptonSelection" &&
      stage != "MassSelection" && stage != "PtSelection")
    throw std::runtime_error("Use Inclusive, LeptonSelection, MassSelection or PtSelection before the jet selection");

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
  auto weights = cloneHistogram(*data, "h_weight_rho");
  if (!weights->Divide(mc.get()))
    throw std::runtime_error("Cannot divide rho histograms");
  weights->SetTitle(";<#rho> [GeV];Data/MC (unit-normalized)");

  int emptyBins = 0, zeroWeights = 0;
  double correctedFraction = 0.0;
  for (int i = 0; i <= mc->GetNbinsX() + 1; ++i) {
    const double d = data->GetBinContent(i);
    const double m = mc->GetBinContent(i);
    if (m > 0.0) {
      if (d == 0.0) {
        ++zeroWeights;
        std::cerr << "WARNING: zero data yield in populated MC rho bin " << i << std::endl;
      }
    } else {
      ++emptyBins;  // Neither sample has entries; unity is only a placeholder.
      weights->SetBinContent(i, 1.0);
    }
    const double w = weights->GetBinContent(i);
    const double error = weights->GetBinError(i);
    if (!std::isfinite(w) || !std::isfinite(error))
      throw std::runtime_error("Non-finite rho weight in bin " + std::to_string(i));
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

  // Evaluate closure in centrality and vz before any further forest access.
  const auto jointPath = directory + "/h3_avg_rho_vs_vz_vs_centrality";
  auto& dataJoint = require<TH3D>(dataFile, jointPath);
  auto& mcJoint = require<TH3D>(mcFile, jointPath);
  checkAxis(*dataJoint.GetXaxis(), *dataSource.GetXaxis());
  checkAxis(*mcJoint.GetXaxis(), *mcSource.GetXaxis());
  checkAxis(*dataJoint.GetYaxis(), *mcJoint.GetYaxis());
  checkAxis(*dataJoint.GetZaxis(), *mcJoint.GetZaxis());
  if (dataJoint.GetSumw2N() == 0)
    throw std::runtime_error("Missing data joint histogram Sumw2");
  auto correctedJoint = reweightJoint(mcJoint, *weights);

  // 5. Persist the weights, input shapes, closure and derivation metadata.
  TFile output(outputFileName, "RECREATE");
  if (output.IsZombie())
    throw std::runtime_error("Cannot create rho weight file");
  output.cd();
  data->Write();
  mc->Write();
  weights->Write();

  auto* closure = output.mkdir("Closure");
  if (!closure)
    throw std::runtime_error("Cannot create closure directory");
  closure->cd();
  correctedJoint->Write();
  writeClosureProjections(dataJoint, "data");
  writeClosureProjections(mcJoint, "mc_before");
  writeClosureProjections(*correctedJoint, "mc_after");
  output.cd();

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
  TNamed("closureSourceHistogram", jointPath.c_str()).Write();
  TNamed("closureUncertainty", "ROOT Sumw2; fixed rho lookup, no weight uncertainty propagation").Write();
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
