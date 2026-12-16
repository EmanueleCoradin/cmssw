// Preliminary joint rho-centrality shape correction followed by vertex-z.
// Reuse the validation and 1D vertex correction of derive_weights_Zll.C.
// This is a histogram-level closure study; no HiForest access is needed.
#include "derive_weights_Zll.C"
#include "TH2D.h"
#include <vector>

namespace zlljointweights {

using namespace zllweights;

double integral(const TH2D& h) {
  return h.Integral(0, h.GetNbinsX() + 1, 0, h.GetNbinsY() + 1);
}

double integral(const TH3D& h) {
  return h.Integral(0, h.GetNbinsX() + 1, 0, h.GetNbinsY() + 1,
                    0, h.GetNbinsZ() + 1);
}

void checkGrouping(const TAxis& axis, int factor) {
  if (factor <= 0 || axis.GetNbins() % factor != 0)
    throw std::runtime_error("Joint rebin factors must be positive divisors of source bin counts");
}

std::vector<double> groupedEdges(const TAxis& axis, int factor) {
  checkGrouping(axis, factor);
  std::vector<double> edges;
  for (int i = 1; i <= axis.GetNbins() + 1; i += factor)
    edges.push_back(axis.GetBinLowEdge(i));
  return edges;
}

int groupedBin(int i, int n, int factor) {
  if (i == 0) return 0;
  if (i == n + 1) return n / factor + 1;
  return 1 + (i - 1) / factor;
}

// Integrate over all vertex bins, retaining the rho and centrality flows.
// Group the original bins by index, rather than looking up floating edges.
std::unique_ptr<TH2D> projectRhoCentrality(const TH3D& source, const char* name,
                                          int rhoRebin, int centralityRebin) {
  const auto rhoEdges = groupedEdges(*source.GetXaxis(), rhoRebin);
  const auto cenEdges = groupedEdges(*source.GetZaxis(), centralityRebin);
  auto h = std::make_unique<TH2D>(name, ";<#rho> [GeV];Centrality [%];Events",
      source.GetNbinsX() / rhoRebin, rhoEdges.data(),
      source.GetNbinsZ() / centralityRebin, cenEdges.data());
  h->SetDirectory(nullptr);
  h->Sumw2();
  std::vector<double> sums(h->GetNcells(), 0.0), sumw2(h->GetNcells(), 0.0);
  for (int ix = 0; ix <= source.GetNbinsX() + 1; ++ix) {
    for (int iz = 0; iz <= source.GetNbinsZ() + 1; ++iz) {
      const int target = h->GetBin(groupedBin(ix, source.GetNbinsX(), rhoRebin),
                                   groupedBin(iz, source.GetNbinsZ(), centralityRebin));
      for (int iy = 0; iy <= source.GetNbinsY() + 1; ++iy) {
        const int bin = source.GetBin(ix, iy, iz);
        sums[target] += source.GetBinContent(bin);
        const double error = source.GetBinError(bin);
        sumw2[target] += error * error;
      }
    }
  }
  for (int i = 0; i < h->GetNcells(); ++i) {
    h->SetBinContent(i, sums[i]);
    h->SetBinError(i, std::sqrt(sumw2[i]));
  }
  h->ResetStats();
  return h;
}

void normalize(TH2D& h) {
  const double total = integral(h);
  if (!std::isfinite(total) || total <= 0.0)
    throw std::runtime_error("Invalid joint histogram integral");
  h.Scale(1.0 / total);
  h.GetZaxis()->SetTitle("Fraction of events per bin");
}

// Direct ratio of the two unit-normalized joint densities. In the opt-in
// diagnostic mode, nonpositive MC cells are masked and the remaining
// weights are rescaled globally to preserve the original signed MC yield.
std::unique_ptr<TH2D> derive(TH2D& data, TH2D& mc, bool allowNonPositiveMC) {
  checkAxis(*data.GetXaxis(), *mc.GetXaxis());
  checkAxis(*data.GetYaxis(), *mc.GetYaxis());
  int invalid = 0, negative = 0, unsupported = 0, cancelled = 0, empty = 0, zeroData = 0;
  for (int ix = 0; ix <= data.GetNbinsX() + 1; ++ix) {
    for (int iz = 0; iz <= data.GetNbinsY() + 1; ++iz) {
      const int bin = data.GetBin(ix, iz);
      const double d = data.GetBinContent(bin), m = mc.GetBinContent(bin);
      const double de = data.GetBinError(bin), me = mc.GetBinError(bin);
      const bool bad = !std::isfinite(d) || !std::isfinite(m) ||
                       !std::isfinite(de) || !std::isfinite(me) || d < 0.0;
      const bool noSupport = m == 0.0 && d > 0.0;
      const bool zeroNet = m == 0.0 && d == 0.0 && me != 0.0;
      if (bad) ++invalid;
      if (m < 0.0) ++negative;
      if (noSupport) ++unsupported;
      if (zeroNet) ++cancelled;
      if (m == 0.0 && d == 0.0 && me == 0.0) ++empty;
      if (m > 0.0 && d == 0.0) ++zeroData;
      if (bad || m < 0.0 || noSupport || zeroNet) {
        std::cerr << (bad || !allowNonPositiveMC ? "WARNING: " : "Zero-weight fallback: ")
                  << "rho bin " << ix << " ["
                  << data.GetXaxis()->GetBinLowEdge(ix) << ", "
                  << data.GetXaxis()->GetBinUpEdge(ix) << "), centrality bin "
                  << iz << " [" << data.GetYaxis()->GetBinLowEdge(iz) << ", "
                  << data.GetYaxis()->GetBinUpEdge(iz) << "): data=" << d
                  << ", MC=" << m << ", MC error=" << me << std::endl;
      }
    }
  }
  std::cout << "Joint bins: invalid=" << invalid << ", negative MC=" << negative
            << ", data with zero MC yield=" << unsupported
            << ", cancelled MC with zero data=" << cancelled
            << ", empty=" << empty << ", populated MC with zero data=" << zeroData << std::endl;
  if (invalid || (!allowNonPositiveMC && (negative || unsupported || cancelled)))
    throw std::runtime_error("Cannot derive joint weights: inspect listed bins or use coarser binning");

  normalize(data);
  normalize(mc);
  auto weights = std::unique_ptr<TH2D>(static_cast<TH2D*>(data.Clone("h2_weight_rho_centrality")));
  weights->SetDirectory(nullptr);
  if (!weights->Divide(&mc))
    throw std::runtime_error("Cannot divide joint histograms");
  weights->GetZaxis()->SetTitle("Data/MC (unit-normalized)");
  double correctedFraction = 0.0;
  for (int bin = 0; bin < weights->GetNcells(); ++bin) {
    const double m = mc.GetBinContent(bin);
    // Keep unity for genuinely empty cells. Mask all other nonpositive
    // MC cells when the diagnostic fallback is enabled.
    if (m <= 0.0) {
      const bool emptyCell = m == 0.0 && data.GetBinContent(bin) == 0.0 &&
                             mc.GetBinError(bin) == 0.0;
      weights->SetBinContent(bin, emptyCell ? 1.0 : 0.0);
      weights->SetBinError(bin, 0.0);
    }
    const double w = weights->GetBinContent(bin);
    if (!std::isfinite(w) || w < 0.0 || !std::isfinite(weights->GetBinError(bin)))
      throw std::runtime_error("Invalid joint weight");
    correctedFraction += m * w;
  }
  if (!std::isfinite(correctedFraction) || correctedFraction <= 0.0 ||
      correctedFraction > 1.0 + 1e-10)
    throw std::runtime_error("Invalid supported data fraction");
  if (std::abs(correctedFraction - 1.0) > 1e-10) {
    if (!allowNonPositiveMC)
      throw std::runtime_error("Joint weights do not preserve the inclusive MC yield");
    // Preserve total signed MC yield by normalizing the supported data
    // shape to unity. Keep masked and genuinely empty cells unchanged.
    const double scale = 1.0 / correctedFraction;
    for (int bin = 0; bin < weights->GetNcells(); ++bin) {
      if (mc.GetBinContent(bin) > 0.0) {
        weights->SetBinContent(bin, weights->GetBinContent(bin) * scale);
        weights->SetBinError(bin, weights->GetBinError(bin) * scale);
      }
    }
    std::cout << "Supported-cell weight renormalization: " << scale << std::endl;
  }
  std::cout << "Data fraction without positive MC support: "
            << 1.0 - correctedFraction << std::endl;
  return weights;
}

std::unique_ptr<TH3D> apply(const TH3D& source, const TH2D& weights,
                            int rhoRebin, int centralityRebin) {
  // The lookup was constructed from the verified source axes.
  if (weights.GetNbinsX() != source.GetNbinsX() / rhoRebin ||
      weights.GetNbinsY() != source.GetNbinsZ() / centralityRebin)
    throw std::runtime_error("Incompatible joint lookup binning");
  auto corrected = std::unique_ptr<TH3D>(
      static_cast<TH3D*>(source.Clone("h3_mc_joint_rho_centrality_corrected")));
  corrected->SetDirectory(nullptr);
  for (int ix = 0; ix <= source.GetNbinsX() + 1; ++ix) {
    for (int iz = 0; iz <= source.GetNbinsZ() + 1; ++iz) {
      const double w = weights.GetBinContent(groupedBin(ix, source.GetNbinsX(), rhoRebin),
                                            groupedBin(iz, source.GetNbinsZ(), centralityRebin));
      for (int iy = 0; iy <= source.GetNbinsY() + 1; ++iy) {
        const int bin = source.GetBin(ix, iy, iz);
        corrected->SetBinContent(bin, w * source.GetBinContent(bin));
        corrected->SetBinError(bin, w * source.GetBinError(bin));
      }
    }
  }
  corrected->ResetStats();
  return corrected;
}

void writeClosure(TH3D& h, const std::string& suffix, int rhoRebin, int centralityRebin) {
  writeClosureProjections(h, suffix);
  auto fine = projectRhoCentrality(h, ("h2_rho_vs_centrality_" + suffix).c_str(), 1, 1);
  normalize(*fine);
  fine->Write();
  auto coarse = projectRhoCentrality(h, ("h2_rho_vs_centrality_coarse_" + suffix).c_str(),
                                    rhoRebin, centralityRebin);
  normalize(*coarse);
  coarse->Write();
}

} // namespace zlljointweights

// Start with coarse 2D bins because the 10% DY sample has limited signed
// effective statistics. Factor 5 in rho gives width 40; factor 10 in
// centrality gives 5% intervals. The fine TH3 is never rebinned.
void derive_joint_weights_Zll(const char* dataFileName,
                             const char* mcFileName,
                             const char* outputFileName = "weights_joint_rho_centrality_vz.root",
                             int rhoRebin = 5,
                             int centralityRebin = 10,
                             const char* zStage = "MassSelection",
                             int vzRebin = 2,
                             bool allowNonPositiveMC = false) {
  using namespace zllweights;
  using namespace zlljointweights;
  const std::string stage = zStage;
  if (stage != "Inclusive" && stage != "LeptonSelection" &&
      stage != "MassSelection" && stage != "PtSelection")
    throw std::runtime_error("Use a Z stage before jet selection");
  for (const char* input : {dataFileName, mcFileName}) {
    std::error_code ec;
    if (std::string(input) == outputFileName || std::filesystem::equivalent(input, outputFileName, ec))
      throw std::runtime_error("Output file must differ from both inputs");
  }
  TFile dataFile(dataFileName, "READ"), mcFile(mcFileName, "READ");
  if (dataFile.IsZombie() || mcFile.IsZombie())
    throw std::runtime_error("Cannot open input analysis files");
  const std::string directory = "Cen0_100/Z/" + stage;
  const std::string jointPath = directory + "/h3_avg_rho_vs_vz_vs_centrality";
  checkInputs(dataFile, mcFile, directory);
  auto& dataJoint = require<TH3D>(dataFile, jointPath);
  auto& mcJoint = require<TH3D>(mcFile, jointPath);
  checkAxis(*dataJoint.GetXaxis(), *mcJoint.GetXaxis());
  checkAxis(*dataJoint.GetYaxis(), *mcJoint.GetYaxis());
  checkAxis(*dataJoint.GetZaxis(), *mcJoint.GetZaxis());
  if (!dataJoint.GetSumw2N() || !mcJoint.GetSumw2N())
    throw std::runtime_error("Missing joint histogram Sumw2");
  checkGrouping(*dataJoint.GetXaxis(), rhoRebin);
  checkGrouping(*dataJoint.GetZaxis(), centralityRebin);
  checkGrouping(*dataJoint.GetYaxis(), vzRebin);
  const double dataIntegral = integral(dataJoint), mcIntegral = integral(mcJoint);
  if (!std::isfinite(dataIntegral) || !std::isfinite(mcIntegral) ||
      dataIntegral <= 0.0 || mcIntegral <= 0.0)
    throw std::runtime_error("Invalid source histogram integral");

  auto data = projectRhoCentrality(dataJoint, "h2_rho_vs_centrality_data", rhoRebin, centralityRebin);
  auto mc = projectRhoCentrality(mcJoint, "h2_rho_vs_centrality_mc", rhoRebin, centralityRebin);
  std::cout << "Derivation histogram: " << jointPath << "\n"
            << "Joint lookup: " << data->GetNbinsX() << " rho bins x "
            << data->GetNbinsY() << " centrality bins (plus flows)" << std::endl;
  auto weights = derive(*data, *mc, allowNonPositiveMC);
  auto corrected = apply(mcJoint, *weights, rhoRebin, centralityRebin);

  // Check closure against the data restricted to positive MC support.
  // Keep the full data as the reference in all output closure histograms.
  auto closure = projectRhoCentrality(*corrected, "joint_closure_check", rhoRebin, centralityRebin);
  normalize(*closure);
  double supportedFraction = 0.0, unsupportedFraction = 0.0;
  for (int i = 0; i < data->GetNcells(); ++i) {
    if (mc->GetBinContent(i) > 0.0)
      supportedFraction += data->GetBinContent(i);
    else
      unsupportedFraction += data->GetBinContent(i);
  }
  if (!std::isfinite(supportedFraction) || supportedFraction <= 0.0)
    throw std::runtime_error("No supported data fraction");
  double maxDifference = 0.0, maxSupportedDifference = 0.0;
  for (int i = 0; i < closure->GetNcells(); ++i) {
    const double value = closure->GetBinContent(i);
    const double target = mc->GetBinContent(i) > 0.0 ?
        data->GetBinContent(i) / supportedFraction : 0.0;
    if (!std::isfinite(value))
      throw std::runtime_error("Non-finite joint closure bin");
    maxDifference = std::max(maxDifference, std::abs(value - data->GetBinContent(i)));
    maxSupportedDifference = std::max(maxSupportedDifference, std::abs(value - target));
  }
  if (maxSupportedDifference > 1e-10)
    throw std::runtime_error("Joint correction does not close on positive MC support");
  std::cout << "Excluded data yield: " << unsupportedFraction * dataIntegral
            << " (" << 100.0 * unsupportedFraction << "%)\n"
            << "Maximum joint bin fraction difference before vz (full data): " << maxDifference << "\n"
            << "Maximum joint bin fraction difference before vz (supported data): "
            << maxSupportedDifference << std::endl;

  std::unique_ptr<TH1D> vzData(dataJoint.ProjectionY("h_vz_data",
      0, dataJoint.GetNbinsX() + 1, 0, dataJoint.GetNbinsZ() + 1, "e"));
  vzData->SetDirectory(nullptr);
  std::unique_ptr<TH1D> vzMC(corrected->ProjectionY("h_vz_mc_joint_rho_centrality_corrected",
      0, corrected->GetNbinsX() + 1, 0, corrected->GetNbinsZ() + 1, "e"));
  vzMC->SetDirectory(nullptr);
  if (vzRebin > 1) {
    vzData->Rebin(vzRebin);
    vzMC->Rebin(vzRebin);
  }
  auto vzWeights = deriveShapeWeights(*vzData, *vzMC, "h_weight_vz", "vz");
  auto finalJoint = reweightJoint(*corrected, *vzWeights, WeightAxis::Vertex,
                                   "h3_mc_joint_rho_centrality_vz_corrected");
  const double correctedIntegral = integral(*corrected), finalIntegral = integral(*finalJoint);
  if (!std::isfinite(correctedIntegral) || !std::isfinite(finalIntegral) ||
      std::abs(correctedIntegral / mcIntegral - 1.0) > 1e-10 ||
      std::abs(finalIntegral / mcIntegral - 1.0) > 1e-10)
    throw std::runtime_error("Joint correction does not preserve inclusive MC yield");

  TFile output(outputFileName, "RECREATE");
  if (output.IsZombie()) throw std::runtime_error("Cannot create weight file");
  output.cd();
  data->Write();
  mc->Write();
  weights->Write();
  vzData->Write();
  vzMC->Write();
  vzWeights->Write();
  auto* closureDir = output.mkdir("Closure");
  if (!closureDir) throw std::runtime_error("Cannot create closure directory");
  closureDir->cd();
  corrected->Write();
  finalJoint->Write();
  writeClosure(dataJoint, "data", rhoRebin, centralityRebin);
  writeClosure(mcJoint, "mc_before", rhoRebin, centralityRebin);
  writeClosure(*corrected, "mc_after_joint_rho_centrality", rhoRebin, centralityRebin);
  writeClosure(*finalJoint, "mc_after_joint_rho_centrality_vz", rhoRebin, centralityRebin);

  output.cd();
  auto* meta = output.mkdir("Metadata");
  if (!meta) throw std::runtime_error("Cannot create metadata directory");
  meta->cd();
  TNamed("weightType", "joint rho-centrality then vz shapes; preliminary").Write();
  TNamed("correctionOrder", "joint rho-centrality then vz").Write();
  for (const auto* key : {"collisionType", "collisionSystem", "leptonChannel"})
    TNamed(key, metadata(dataFile, key).c_str()).Write();
  TParameter<int>("correctedElectrons",
      require<TParameter<int>>(dataFile, "Metadata/correctedElectrons").GetVal()).Write();
  TNamed("sourceHistogram", jointPath.c_str()).Write();
  TNamed("closureSourceHistogram", jointPath.c_str()).Write();
  TNamed("dataFile", dataFileName).Write();
  TNamed("mcFile", mcFileName).Write();
  const auto* trigger = mcFile.Get<TNamed>("Metadata/mcTriggerPath");
  TNamed("mcTriggerPath", trigger ? trigger->GetTitle() : "").Write();
  const auto* dataTrigger = dataFile.Get<TNamed>("Metadata/dataTriggerPath");
  TNamed("dataTriggerPath", dataTrigger ? dataTrigger->GetTitle() : "").Write();
  TNamed("flowPolicy", "separate flows; included in normalization").Write();
  TNamed("emptyBinPolicy", allowNonPositiveMC ?
      "unity for truly empty cells; zero for other nonpositive MC cells; supported weights renormalized to preserve signed MC yield" :
      "unity for truly empty cells; unsupported data, cancelled MC or negative yields rejected").Write();
  TNamed("closureUncertainty", "ROOT Sumw2; fixed joint and vz lookups, no weight uncertainty propagation").Write();
  TParameter<int>("rhoRebin", rhoRebin).Write();
  TParameter<int>("centralityRebin", centralityRebin).Write();
  TParameter<int>("vzRebin", vzRebin).Write();
  TParameter<int>("allowNonPositiveMC", allowNonPositiveMC).Write();
  TParameter<double>("dataIntegral", dataIntegral).Write();
  TParameter<double>("mcIntegral", mcIntegral).Write();
  TParameter<double>("jointCorrectedMCIntegral", correctedIntegral).Write();
  TParameter<double>("jointVzCorrectedMCIntegral", finalIntegral).Write();
  TParameter<double>("maxJointClosureDifference", maxDifference).Write();
  TParameter<double>("maxSupportedJointClosureDifference", maxSupportedDifference).Write();
  TParameter<double>("unsupportedDataFraction", unsupportedFraction).Write();
  TParameter<double>("unsupportedDataYield", unsupportedFraction * dataIntegral).Write();
  require<TList>(dataFile, directory + "/Selections").Write("Selections", TObject::kSingleKey);
  output.Close();
  std::cout << "Wrote joint rho-centrality and vz weights to " << outputFileName << std::endl;
}
