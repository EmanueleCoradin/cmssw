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
               const std::string& leptonChannel, bool correctedElectrons) {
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
    if (metadata("correctionOrder") != "rho then vz from rho-corrected MC")
      throw std::runtime_error("Expected sequential rho and vertex weights");

    sourceHistogram_ = metadata("sourceHistogram");
    sourceDataFile_ = metadata("dataFile");
    sourceMCFile_ = metadata("mcFile");
    // Legacy weight files predate the optional MC trigger selection.
    if (auto* trigger = file.Get<TNamed>("Metadata/mcTriggerPath"))
      sourceMCTriggerPath_ = trigger->GetTitle();
    rho_ = load(file, "h_weight_rho");
    vz_ = load(file, "h_weight_vz");
  }

  double weight(double avgRho, double vz) const {
    const double result = lookup(*rho_, avgRho) * lookup(*vz_, vz);
    if (!std::isfinite(result))
      throw std::runtime_error("Non-finite combined event correction");
    return result;
  }

  const std::string& sourceHistogram() const { return sourceHistogram_; }
  const std::string& sourceDataFile() const { return sourceDataFile_; }
  const std::string& sourceMCFile() const { return sourceMCFile_; }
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

  std::unique_ptr<TH1D> rho_;
  std::unique_ptr<TH1D> vz_;
  std::string sourceHistogram_;
  std::string sourceDataFile_;
  std::string sourceMCFile_;
  std::string sourceMCTriggerPath_;
};

}  // namespace zll

#endif  // ZLL_EVENT_WEIGHTS_H
