#ifndef ZLL_EVENT_WEIGHTS_H
#define ZLL_EVENT_WEIGHTS_H

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "TDirectory.h"
#include "TFile.h"
#include "TH1D.h"
#include "TNamed.h"
#include "TParameter.h"

namespace zll {

// Optional PbPb MC shape corrections. Own detached histograms so the
// input ROOT file is closed before the event loop.
class EventWeights {
public:
  EventWeights(const char* fileName, const char* collisionType,
               const std::string& leptonChannel, bool correctedElectrons,
               bool centralityOnly = false,
               const std::string& expectedCentrality = "Cen0_100") {
    TDirectory::TContext context;
    TFile file(fileName, "READ");
    if (file.IsZombie() || file.TestBit(TFile::kRecovered))
      throw std::runtime_error(std::string("Cannot open intact weight file: ") + fileName);

    const auto metadata = [&](const char* name) {
      auto* value = file.Get<TNamed>((std::string("Metadata/") + name).c_str());
      if (!value)
        throw std::runtime_error(std::string("Missing weight metadata: ") + name);
      return std::string(value->GetTitle());
    };

    if (metadata("collisionType") != collisionType ||
        metadata("collisionSystem") != "PbPb" ||
        metadata("leptonChannel") != leptonChannel)
      throw std::runtime_error("Incompatible event weight configuration");
    auto* correction = file.Get<TParameter<int>>("Metadata/correctedElectrons");
    if (!correction || correction->GetVal() != static_cast<int>(correctedElectrons))
      throw std::runtime_error("Incompatible electron energy correction in weight file");
    // Legacy files without this metadata were derived in Cen0_100.
    // Class-dependent weights must explicitly identify their interval.
    const auto* centrality = file.Get<TNamed>("Metadata/derivationCentrality");
    const std::string derivedCentrality = centrality ? centrality->GetTitle() : "Cen0_100";
    if (derivedCentrality != expectedCentrality)
      throw std::runtime_error(std::string("Wrong derivation centrality in ") + fileName +
                               ": expected " + expectedCentrality + ", got " + derivedCentrality);
    const auto order = metadata("correctionOrder");
    if (expectedCentrality != "Cen0_100" &&
        (centralityOnly || order != "rho then vz from rho-corrected MC"))
      throw std::runtime_error("Centrality-dependent corrections require rho and vz only");
    const bool skipRho = order == "centrality then vz";
    if (order == "centrality then rho then vz" || skipRho) {
      centrality_ = load(file, "h_weight_centrality");
    } else if (order != "rho then vz from rho-corrected MC") {
      throw std::runtime_error("Expected sequential rho/vz, centrality/vz or centrality/rho/vz weights");
    }
    if (centralityOnly && !centrality_)
      throw std::runtime_error("Centrality-only correction requires a centrality weight histogram");
    if (centralityOnly) {
      description_ = "generator weight * centrality";
      suffix_ = "_centralityWeighted";
    } else if (skipRho) {
      description_ = "generator weight * centrality * vz";
      suffix_ = "_centralityVzWeighted";
    } else if (centrality_) {
      description_ = "generator weight * centrality * rho * vz";
      suffix_ = "_centralityRhoVzWeighted";
    } else {
      description_ = "generator weight * rho * vz";
      suffix_ = "_rhoVzWeighted";
    }

    sourceHistogram_ = metadata("sourceHistogram");
    if (expectedCentrality != "Cen0_100" &&
        sourceHistogram_.compare(0, expectedCentrality.size() + 1, expectedCentrality + "/") != 0)
      throw std::runtime_error(std::string("Wrong source histogram centrality in ") + fileName);
    if (auto* normalization = file.Get<TNamed>("Metadata/rhoNormalization"))
      rhoNormalization_ = normalization->GetTitle();
    if (rhoNormalization_ != "selected" && rhoNormalization_ != "inclusive")
      throw std::runtime_error("Unknown rho normalization prescription");
    if (rhoNormalization_ == "inclusive") {
      if (expectedCentrality == "Cen0_100" || centralityOnly ||
          order != "rho then vz from rho-corrected MC")
        throw std::runtime_error("Inclusive-normalized rho weights require a selected class and rho/vz only");
      rhoMCSourceHistogram_ = metadata("rhoMCSourceHistogram");
      if (rhoMCSourceHistogram_ != "Cen0_100" + sourceHistogram_.substr(expectedCentrality.size()))
        throw std::runtime_error("Inclusive-normalized rho weights require the inclusive MC source at the same stage");
    } else {
      auto* source = file.Get<TNamed>("Metadata/rhoMCSourceHistogram");
      rhoMCSourceHistogram_ = source ? source->GetTitle() : sourceHistogram_;
    }
    sourceDataFile_ = metadata("dataFile");
    sourceMCFile_ = metadata("mcFile");
    // Legacy weight files predate the optional MC trigger selection.
    if (auto* trigger = file.Get<TNamed>("Metadata/mcTriggerPath"))
      sourceMCTriggerPath_ = trigger->GetTitle();
    if (!centralityOnly) {
      if (!skipRho) rho_ = load(file, "h_weight_rho");
      vz_ = load(file, "h_weight_vz");
    }
  }

  double weight(double avgRho, double vz, double centrality) const {
    double result = centrality_ ? lookup(*centrality_, centrality) : 1.0;
    if (rho_) result *= lookup(*rho_, avgRho);
    if (vz_) result *= lookup(*vz_, vz);
    if (!std::isfinite(result))
      throw std::runtime_error("Non-finite combined event correction");
    return result;
  }

  bool usesRho() const { return static_cast<bool>(rho_); }
  const std::string& description() const { return description_; }
  const std::string& suffix() const { return suffix_; }
  const std::string& sourceHistogram() const { return sourceHistogram_; }
  const std::string& sourceDataFile() const { return sourceDataFile_; }
  const std::string& sourceMCFile() const { return sourceMCFile_; }
  const std::string& rhoNormalization() const { return rhoNormalization_; }
  const std::string& rhoMCSourceHistogram() const { return rhoMCSourceHistogram_; }
  const std::string& sourceMCTriggerPath() const { return sourceMCTriggerPath_; }

private:
  static std::unique_ptr<TH1D> load(TFile& file, const char* name) {
    auto* hist = file.Get<TH1D>(name);
    if (!hist || hist->GetNbinsX() <= 0)
      throw std::runtime_error(std::string("Missing or invalid event weight histogram: ") + name);
    auto result = std::unique_ptr<TH1D>(static_cast<TH1D*>(hist->Clone()));
    result->SetDirectory(nullptr);
    for (int i = 0; i <= result->GetNbinsX() + 1; ++i) {
      const double w = result->GetBinContent(i);
      if (!std::isfinite(w) || w < 0.0)
        throw std::runtime_error(std::string("Invalid event weight in ") + name);
    }
    return result;
  }

  static double lookup(const TH1D& hist, double value) {
    if (!std::isfinite(value))
      throw std::runtime_error("Non-finite event reweighting variable");
    // Match the histogram filling convention, including separate flow bins.
    // Keep the derivation's empty-bin policy; no interpolation or clipping.
    return hist.GetBinContent(hist.GetXaxis()->FindFixBin(value));
  }

  std::unique_ptr<TH1D> centrality_;
  std::unique_ptr<TH1D> rho_;
  std::unique_ptr<TH1D> vz_;
  std::string description_;
  std::string suffix_;
  std::string sourceHistogram_;
  std::string sourceDataFile_;
  std::string sourceMCFile_;
  std::string rhoNormalization_ = "selected";
  std::string rhoMCSourceHistogram_;
  std::string sourceMCTriggerPath_;
};

}  // namespace zll

#endif  // ZLL_EVENT_WEIGHTS_H
