// Preliminary absolute-normalized Data/DY comparisons for the Zll analyzer.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TClass.h"
#include "TColor.h"
#include "TDirectory.h"
#include "TFile.h"
#include "TGraphErrors.h"
#include "TH1.h"
#include "THStack.h"
#include "TLegend.h"
#include "TLatex.h"
#include "TLine.h"
#include "TList.h"
#include "TNamed.h"
#include "TObjString.h"
#include "TObjArray.h"
#include "TROOT.h"
#include "RVersion.h"
#include "TPad.h"
#include "TString.h"
#include "TKey.h"
#include "TParameter.h"
#include "StackConfig_Zll.h"
#include "tdrstyle.C"

namespace zllstack {

// ============================================================
// 1. Plot style and process colours
// ============================================================

// Process colours follow the pinned Trieste Zmm stack.
constexpr const char* dyColor = "#e42536";
constexpr const char* ttColor = "#5790fc";
constexpr const char* dibosonColor = "#9c9ca1";
constexpr const char* otherColor = "#f89c20";

// ============================================================
// 2. ROOT directory traversal and output hierarchy
// ============================================================

// Discover yield histograms from data, using full ROOT object paths.
void collectHistograms(TDirectory* directory,
                       const std::string& prefix,
                       std::vector<std::string>& histPaths) {
  TIter next(directory->GetListOfKeys());
  std::set<std::string> visited;

  while (auto* key = static_cast<TKey*>(next())) {
    const std::string name = key->GetName();
    if (!visited.insert(name).second)
      continue;

    // Normalization metadata and WP efficiencies are not yield histograms.
    if (name == "Metadata" || name == "Efficiency")
      continue;

    const std::string path = prefix.empty() ? name : prefix + "/" + name;
    auto* cls = TClass::GetClass(key->GetClassName());
    if (!cls)
      continue;

    if (cls->InheritsFrom(TDirectory::Class())) {
      auto* subdir = directory->GetDirectory(name.c_str());
      if (!subdir)
        throw std::runtime_error("Cannot read directory: " + path);
      collectHistograms(subdir, path, histPaths);
    } else if (cls->InheritsFrom(TH1::Class())) {
      auto* hist = directory->Get<TH1>(name.c_str());
      if (hist && hist->GetDimension() == 1)
        histPaths.push_back(path);
    }
  }
}

// Create each parent directory explicitly, including nested stages/radii.
TDirectory* getOutputDirectory(TDirectory* root, const std::string& histPath) {
  auto* directory = root;
  std::size_t start = 0;
  auto slash = histPath.find('/');
  while (slash != std::string::npos) {
    const auto name = histPath.substr(start, slash - start);
    auto* child = directory->GetDirectory(name.c_str());
    if (!child)
      child = directory->mkdir(name.c_str());
    if (!child)
      throw std::runtime_error("Cannot create output directory: " + histPath.substr(0, slash));
    directory = child;
    start = slash + 1;
    slash = histPath.find('/', start);
  }
  return directory;
}

// ============================================================
// 3. Analysis metadata and plot annotations
// ============================================================

// Configuration metadata is optional for analysis files predating its introduction.
std::string readMetadata(TFile& file, const char* name) {
  const auto path = std::string("Metadata/") + name;
  auto* value = file.Get<TNamed>(path.c_str());
  return value ? value->GetTitle() : "";
}

std::string collisionLabel(TFile& dataFile, double lumi_pb) {
  const auto system = readMetadata(dataFile, "collisionSystem");
  const auto* energy = dataFile.Get<TParameter<double>>("Metadata/collisionEnergyTeV");
  const auto lumi = system == "PbPb"
      ? TString::Format("%.3g nb^{-1}", lumi_pb * 1000.0)
      : TString::Format("%.3g pb^{-1}", lumi_pb);
  std::string label = system.empty() ? "" : system + " ";
  label += lumi.Data();
  if (energy && std::isfinite(energy->GetVal()) && energy->GetVal() > 0.0)
    label += TString::Format(" (%.3g TeV)", energy->GetVal()).Data();
  return label;
}

void checkConfiguration(TFile& dataFile, TFile& mcFile) {
  bool missingMetadata = false;
  for (const auto* key : {"collisionType", "collisionSystem", "leptonChannel"}) {
    const auto dataValue = readMetadata(dataFile, key);
    const auto mcValue = readMetadata(mcFile, key);
    if (dataValue.empty() || mcValue.empty()) {
      missingMetadata = true;
      continue;
    }
    if (dataValue != mcValue)
      throw std::runtime_error(std::string("Incompatible analysis metadata: ") + key);
  }

  const auto dataTrigger = readMetadata(dataFile, "dataTriggerPath");
  const auto mcTrigger = readMetadata(mcFile, "mcTriggerPath");
  if (!dataTrigger.empty() && dataTrigger != mcTrigger)
    throw std::runtime_error("Incompatible explicit data and MC trigger selections");

  const auto* dataEnergy = dataFile.Get<TParameter<double>>("Metadata/collisionEnergyTeV");
  const auto* mcEnergy = mcFile.Get<TParameter<double>>("Metadata/collisionEnergyTeV");
  if (dataEnergy && mcEnergy && dataEnergy->GetVal() != mcEnergy->GetVal())
    throw std::runtime_error("Incompatible collision energies");

  const auto* dataCorrection = dataFile.Get<TParameter<int>>("Metadata/correctedElectrons");
  const auto* mcCorrection = mcFile.Get<TParameter<int>>("Metadata/correctedElectrons");
  if (dataCorrection && mcCorrection && dataCorrection->GetVal() != mcCorrection->GetVal())
    throw std::runtime_error("Incompatible electron correction configurations");

  const auto* dataFlag = dataFile.Get<TParameter<int>>("Metadata/isData");
  const auto* mcFlag = mcFile.Get<TParameter<int>>("Metadata/isData");
  if ((dataFlag && !dataFlag->GetVal()) || (mcFlag && mcFlag->GetVal()))
    throw std::runtime_error("Input metadata does not match the Data/MC file roles");

  if (missingMetadata)
    std::cerr << "WARNING: Missing global configuration metadata; "
                 "only available metadata will be used" << std::endl;
}

using SelectionList = std::vector<std::string>;

std::optional<SelectionList> readSelections(TFile& file, const std::string& directory) {
  const auto path = directory.empty() ? "Selections" : directory + "/Selections";
  auto* list = file.Get<TList>(path.c_str());
  if (!list)
    return std::nullopt;

  SelectionList selections;
  TIter next(list);
  while (auto* object = next()) {
    auto* text = dynamic_cast<TObjString*>(object);
    if (!text)
      throw std::runtime_error("Invalid selection metadata at " + path);
    selections.emplace_back(text->GetString().Data());
  }
  return selections;
}

void drawAnnotations(TPad& pad,
                     const std::string& label,
                     const SelectionList& selections) {
  const double left = pad.GetLeftMargin();
  const double right = 1.0 - pad.GetRightMargin();
  const double top = 1.0 - pad.GetTopMargin();

  TLatex text;
  text.SetNDC();
  text.SetTextColor(kBlack);
  text.SetTextAlign(11);
  text.SetTextFont(61);
  text.SetTextSize(0.048);
  text.DrawLatexNDC(left, top + 0.018, "CMS");

  text.SetTextFont(52);
  text.SetTextSize(0.031);
  text.DrawLatexNDC(left + 0.115, top + 0.018, "Work in progress");

  text.SetTextAlign(31);
  text.SetTextFont(42);
  text.SetTextSize(0.034);
  text.DrawLatexNDC(right, top + 0.018, label.c_str());

  // Show the entire ordered list; no physics cuts are inferred from the path.
  text.SetTextAlign(13);
  const double spacing = std::min(0.035, 0.32 / std::max<std::size_t>(1, selections.size()));
  text.SetTextSize(0.82 * spacing);
  double y = top - 0.025;
  for (const auto& selection : selections) {
    text.DrawLatexNDC(left + 0.025, y, selection.c_str());
    y -= spacing;
  }
}

// ============================================================
// 4. Histogram compatibility and integrated yield diagnostics
// ============================================================

bool compatibleBinning(const TH1& data, const TH1& mc) {
  if (data.GetDimension() != 1 || mc.GetDimension() != 1 ||
      data.GetNbinsX() != mc.GetNbinsX())
    return false;

  for (int i = 1; i <= data.GetNbinsX() + 1; ++i) {
    if (data.GetXaxis()->GetBinLowEdge(i) != mc.GetXaxis()->GetBinLowEdge(i))
      return false;
  }
  return true;
}

// Comparison-only yield factors at the Z mass selection. Use the same
// absolute normalization convention for both MC inputs. Never fit a separate
// factor for each histogram or each later selection stage.
using CentralityYieldFactors = std::map<std::string, double>;
constexpr const char* yieldMatchAnchor = "Z/MassSelection/h_avg_rho";

bool yieldMatchClose(double a, double b, double extraScale = 0.0) {
  return std::isfinite(a) && std::isfinite(b) &&
      std::abs(a - b) <= 1e-8 * std::max({1.0, std::abs(a), std::abs(b), extraScale});
}

CentralityYieldFactors deriveYieldMatchFactors(TFile& before, TFile& after,
                                                double beforeSumGenWeights) {
  if (readMetadata(before, "collisionSystem") != "PbPb" ||
      readMetadata(after, "collisionSystem") != "PbPb" ||
      readMetadata(before, "eventWeight") != "generator weight" ||
      readMetadata(after, "eventWeight") != "generator weight * rho * vz (by centrality)")
    throw std::runtime_error("Yield matching requires unweighted PbPb MC and centrality-dependent rho/vz MC");

  // Both outputs must represent the same generator sample and trigger.
  for (const auto* key : {"sampleName", "collisionType", "leptonChannel", "mcTriggerPath"}) {
    if (readMetadata(before, key) != readMetadata(after, key))
      throw std::runtime_error(std::string("Incompatible yield-match MC metadata: ") + key);
  }
  for (const auto* key : {"nEvents", "nTriggerPassed"}) {
    const auto path = std::string("Metadata/") + key;
    auto* a = before.Get<TParameter<Long64_t>>(path.c_str());
    auto* b = after.Get<TParameter<Long64_t>>(path.c_str());
    if (((a == nullptr) != (b == nullptr)) || (a && b && a->GetVal() != b->GetVal()) ||
        (std::string(key) == "nEvents" && !a))
      throw std::runtime_error("Incompatible yield-match MC counts: " + path);
  }
  const auto* afterSum = after.Get<TParameter<double>>("Metadata/sumGenWeights");
  if (!afterSum || afterSum->GetVal() <= 0.0 ||
      !yieldMatchClose(beforeSumGenWeights, afterSum->GetVal()))
    throw std::runtime_error("Yield-match MC inputs have different generator normalization");

  CentralityYieldFactors factors;
  for (const auto* stage : {"Cen0_30", "Cen30_80", "Cen80_100"}) {
    const std::string path = std::string(stage) + "/" + yieldMatchAnchor;
    auto* a = before.Get<TH1>(path.c_str());
    auto* b = after.Get<TH1>(path.c_str());
    const auto directory = path.substr(0, path.find_last_of('/'));
    const auto selA = readSelections(before, directory);
    const auto selB = readSelections(after, directory);
    if (!a || !b || !compatibleBinning(*a, *b) ||
        !selA || !selB || *selA != *selB)
      throw std::runtime_error("Incompatible or missing yield-match anchor: " + path);

    const double raw = a->Integral(0, a->GetNbinsX() + 1);
    const double corrected = b->Integral(0, b->GetNbinsX() + 1);
    if (!std::isfinite(raw) || !std::isfinite(corrected) || raw <= 0.0 || corrected <= 0.0)
      throw std::runtime_error("Non-positive or invalid yield-match anchor: " + path);

    // Account for tiny differences in floating-point accumulation of the
    // same generator denominator between serial and merged analyses.
    const double factor = (corrected / afterSum->GetVal()) / (raw / beforeSumGenWeights);
    if (!std::isfinite(factor) || factor <= 0.0)
      throw std::runtime_error("Invalid yield-match factor: " + path);
    if (std::string(stage) == "Cen80_100" && !yieldMatchClose(factor, 1.0))
      throw std::runtime_error("Expected unchanged 80-100% MC in yield-match reference");
    factors.emplace(stage, std::string(stage) == "Cen80_100" ? 1.0 : factor);
    std::cout << "Yield match " << stage << ": original=" << raw
              << ", corrected=" << corrected << ", factor=" << factors.at(stage) << std::endl;
  }
  return factors;
}

// Work only with detached clones: inclusive reconstruction must always
// read unscaled exclusive histograms, even after they have been plotted.
std::unique_ptr<TH1> yieldMatchedHistogram(TFile& before, const std::string& path,
                                           const TH1& original,
                                           const CentralityYieldFactors& factors) {
  const auto slash = path.find('/');
  const std::string stage = path.substr(0, slash);
  auto result = std::unique_ptr<TH1>(static_cast<TH1*>(original.Clone()));
  result->SetDirectory(nullptr);
  if (stage != "Cen0_100") {
    const auto factor = factors.find(stage);
    if (factor == factors.end())
      return nullptr;
    result->Scale(factor->second);
    return result;
  }

  // The inclusive histogram must equal the sum of the three disjoint
  // classes, bin by bin (including flow bins and sum of squared weights).
  // If a histogram exists only inclusively or has class-dependent binning,
  // skip it rather than assign an incorrect inclusive correction.
  std::vector<std::pair<TH1*, double>> components;
  for (const auto& [className, factor] : factors) {
    auto* h = before.Get<TH1>((className + path.substr(slash)).c_str());
    if (!h || !compatibleBinning(original, *h) || h->GetSumw2N() == 0)
      return nullptr;
    components.emplace_back(h, factor);
  }
  for (int bin = 0; bin <= original.GetNbinsX() + 1; ++bin) {
    double sum = 0.0, sumAbs = 0.0, variance = 0.0;
    for (const auto& [h, factor] : components) {
      const auto n = h->GetBinContent(bin);
      sum += n;
      sumAbs += std::abs(n);
      const auto error = h->GetBinError(bin);
      variance += error * error;
    }
    const double originalError = original.GetBinError(bin);
    if (!yieldMatchClose(sum, original.GetBinContent(bin), sumAbs + std::sqrt(variance)) ||
        !yieldMatchClose(variance, originalError * originalError))
      return nullptr;
  }
  result->Reset();
  for (const auto& [h, factor] : components) {
    if (!result->Add(h, factor))
      throw std::runtime_error("Could not reconstruct yield-matched inclusive histogram: " + path);
  }
  return result;
}

void printMassYields(const TH1& data, const TH1& mc, const std::string& path) {
  constexpr double massMin = 70.0;
  constexpr double massMax = 110.0;

  const auto binMin = data.GetXaxis()->FindFixBin(massMin);
  const auto binMax = data.GetXaxis()->FindFixBin(massMax) - 1;
  if (binMin < 1 || binMax > data.GetNbinsX() || binMax < binMin ||
      data.GetXaxis()->GetBinLowEdge(binMin) != massMin ||
      data.GetXaxis()->GetBinUpEdge(binMax) != massMax) {
    std::cerr << "WARNING: Mass window does not align with binning: " << path << std::endl;
    return;
  }

  double dataError = 0.0;
  double mcError = 0.0;
  const auto dataYield = data.IntegralAndError(binMin, binMax, dataError);
  const auto mcYield = mc.IntegralAndError(binMin, binMax, mcError);

  std::cout << "\n" << path << "\n"
            << "Mass window: [" << massMin << ", " << massMax << ") GeV\n"
            << "Data yield: " << dataYield << " +/- " << dataError << "\n"
            << "MC yield:   " << mcYield << " +/- " << mcError << std::endl;

  if (mcYield > 0) {
    const auto ratio = dataYield / mcYield;
    const auto ratioError = std::hypot(dataError / mcYield,
                                      ratio * mcError / mcYield);
    std::cout << "Data/MC:    " << ratio << " +/- " << ratioError << std::endl;
  }
}

// ============================================================
// 5. Draw and serialize a single Data/MC comparison
// ============================================================

void drawStack(TH1* h_data,
               TH1* h_mc,
               TDirectory* outputDir,
               const std::string& label,
               const SelectionList& selections,
               const char* mcLabel,
                const std::filesystem::path& pdfPath) {
  // 5.1. Style the input histograms and construct the MC stack.
  h_data->SetMarkerStyle(20);
  h_data->SetMarkerSize(1.0);
  h_data->SetMarkerColor(kBlack);
  h_data->SetLineColor(kBlack);

  h_mc->SetFillColor(TColor::GetColor(dyColor));
  h_mc->SetFillStyle(1001);
  h_mc->SetLineColor(h_mc->GetFillColor());

  THStack stack("stack", "");
  stack.Add(h_mc);

  // 5.2. Build the ratio points and statistical uncertainty bands bin by bin.
  // The numerator errors and the MC statistical band are intentionally
  // separate: the ratio point errors contain only the data uncertainty.
  TGraphErrors mcBand;
  mcBand.SetName("mcStatBand");
  TGraphErrors ratioPoints;
  ratioPoints.SetName("dataMCRatio");
  TGraphErrors ratioBand;
  ratioBand.SetName("mcRatioStatBand");

  double yMax = 0.0;
  double yMin = 0.0;
  double ratioMax = 2.0;
  double ratioMin = 0.0;
  for (int i = 1; i <= h_data->GetNbinsX(); ++i) {
    const auto x = h_data->GetXaxis()->GetBinCenter(i);
    const auto dx = 0.5 * h_data->GetXaxis()->GetBinWidth(i);
    const auto data = h_data->GetBinContent(i);
    const auto mc = h_mc->GetBinContent(i);
    const auto dataError = h_data->GetBinError(i);
    const auto mcError = h_mc->GetBinError(i);

    if (std::isfinite(data) && std::isfinite(dataError)) {
      yMax = std::max(yMax, data + dataError);
      yMin = std::min(yMin, data - dataError);
    }
    if (std::isfinite(mc) && std::isfinite(mcError)) {
      yMax = std::max(yMax, mc + mcError);
      yMin = std::min(yMin, mc - mcError);
      const int n = mcBand.GetN();
      mcBand.SetPoint(n, x, mc);
      mcBand.SetPointError(n, dx, mcError);
    }

    // A non-positive signed MC yield does not define a useful ratio.
    if (!std::isfinite(mc) || mc <= 0.0 || !std::isfinite(mcError))
      continue;

    const auto relativeMCError = mcError / mc;
    if (std::isfinite(relativeMCError)) {
      const int n = ratioBand.GetN();
      ratioBand.SetPoint(n, x, 1.0);
      ratioBand.SetPointError(n, dx, relativeMCError);
      ratioMin = std::min(ratioMin, 1.0 - relativeMCError);
      ratioMax = std::max(ratioMax, 1.0 + relativeMCError);
    }

    const auto ratio = data / mc;
    const auto ratioError = dataError / mc;
    if (!std::isfinite(ratio) || !std::isfinite(ratioError))
      continue;
    const int n = ratioPoints.GetN();
    ratioPoints.SetPoint(n, x, ratio);
    ratioPoints.SetPointError(n, 0.0, ratioError);
    ratioMin = std::min(ratioMin, ratio - ratioError);
    ratioMax = std::max(ratioMax, ratio + ratioError);
  }

  // 5.3. Style the statistical bands and ratio markers.
  mcBand.SetFillColor(kGray + 2);
  mcBand.SetFillStyle(3354);
  mcBand.SetLineColor(kGray + 2);
  ratioBand.SetFillColor(kGray);
  ratioBand.SetFillStyle(1001);
  ratioBand.SetLineColor(kGray);
  ratioPoints.SetMarkerStyle(20);
  ratioPoints.SetMarkerSize(0.8);
  ratioPoints.SetMarkerColor(kBlack);
  ratioPoints.SetLineColor(kBlack);

  // 5.4. Configure the lower-panel frame and unity reference line.
  // Preserve the exact input binning, including variable bin widths.
  auto ratioFrame = std::unique_ptr<TH1>(static_cast<TH1*>(h_data->Clone("ratioFrame")));
  ratioFrame->SetDirectory(nullptr);
  ratioFrame->Reset();
  ratioFrame->SetStats(false);
  ratioFrame->GetYaxis()->SetTitle("Data/MC");
  ratioFrame->GetYaxis()->SetNdivisions(505);
  ratioFrame->GetYaxis()->SetTitleSize(0.105);
  ratioFrame->GetYaxis()->SetTitleOffset(0.55);
  ratioFrame->GetYaxis()->SetLabelSize(0.085);
  ratioFrame->GetXaxis()->SetTitleSize(0.11);
  ratioFrame->GetXaxis()->SetLabelSize(0.09);
  ratioFrame->GetXaxis()->SetTitleOffset(1.05);
  ratioFrame->SetMinimum(ratioMin < 0.0 ? 1.10 * ratioMin : 0.0);
  ratioFrame->SetMaximum(ratioMax > 2.0 ? 1.10 * ratioMax : 2.0);

  TLine unity(h_data->GetXaxis()->GetXmin(), 1.0,
              h_data->GetXaxis()->GetXmax(), 1.0);
  unity.SetLineStyle(2);
  unity.SetLineColor(kBlack);

  // 5.5. Create the legend and aligned upper/lower pads.
  TLegend legend(0.73, 0.74, 0.96, 0.89);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.SetTextFont(42);
  legend.SetTextSize(0.035);
  legend.AddEntry(h_data, "Data", "lep");
  legend.AddEntry(h_mc, mcLabel, "f");
  legend.AddEntry(&mcBand, "MC stat.", "f");

  TCanvas canvas(h_data->GetName(), "", 800, 850);
  TPad upper("upper", "", 0.0, 0.30, 1.0, 1.0);
  TPad lower("lower", "", 0.0, 0.0, 1.0, 0.30);
  upper.SetLeftMargin(0.16);
  upper.SetRightMargin(0.035);
  upper.SetTopMargin(0.09);
  upper.SetBottomMargin(0.025);
  lower.SetLeftMargin(upper.GetLeftMargin());
  lower.SetRightMargin(upper.GetRightMargin());
  lower.SetTopMargin(0.025);
  lower.SetBottomMargin(0.32);
  upper.Draw();
  lower.Draw();

  // 5.6. Draw the absolute yields, data and MC uncertainty.
  upper.cd();
  stack.Draw("HIST");
  stack.GetXaxis()->SetTitle("");
  stack.GetXaxis()->SetLabelSize(0.0);
  stack.GetYaxis()->SetTitle(h_data->GetYaxis()->GetTitle());

  // Reserve vertical space above the distributions for the full selection list.
  const double headroom = selections.empty() ? 1.3 : 1.0 / (1.0 - std::min(0.55, 0.18 + 0.045 * selections.size()));
  stack.SetMaximum(yMax > 0.0 ? headroom * yMax : 1.0);
  stack.SetMinimum(1.15 * yMin);

  if (mcBand.GetN() > 0)
    mcBand.Draw("2 SAME");
  h_data->Draw("E1 SAME");
  legend.Draw();
  drawAnnotations(upper, label, selections);
  upper.RedrawAxis();

  // 5.7. Draw the ratio with data errors and the relative MC uncertainty.
  lower.cd();
  ratioFrame->Draw("AXIS");
  if (ratioBand.GetN() > 0)
    ratioBand.Draw("2 SAME");
  unity.Draw("SAME");
  if (ratioPoints.GetN() > 0)
    ratioPoints.Draw("P SAME");
  lower.RedrawAxis();

  // 5.8. Serialize and export the complete canvas in matching directories.
  canvas.cd();
  upper.Modified();
  lower.Modified();
  canvas.Modified();
  canvas.Update();
  TDirectory::TContext context(outputDir);
  // ROOT < 6.32 only streams the global color table after >50 new colors.
  // Persist the actual CMS RGB color in every canvas, even when opened alone.
#if ROOT_VERSION_CODE >= ROOT_VERSION(6,32,0)
  TColor::DefinedColors(1);
  const auto written = canvas.Write();
  TColor::DefinedColors(-1);
#else
  TObjArray colors;
  colors.SetName("ListOfColors");  // recognized by TCanvas::Streamer on read
  colors.SetOwner(false);
  auto* color = gROOT->GetColor(h_mc->GetFillColor());
  if (!color)
    throw std::runtime_error("Missing CMS DY color");
  colors.Add(color);
  // Reset the legacy change counter to avoid a second ListOfColors entry.
  TColor::DefinedColors();
  auto* primitives = canvas.GetListOfPrimitives();
  primitives->Add(&colors);
  Int_t written;
  try {
    written = canvas.Write();
  } catch (...) {
    primitives->Remove(&colors);
    throw;
  }
  primitives->Remove(&colors);
#endif
  if (written <= 0)
    throw std::runtime_error("Cannot write canvas: " + std::string(canvas.GetName()));

  if (!pdfPath.empty()) {
    std::filesystem::create_directories(pdfPath.parent_path());
    canvas.Print(pdfPath.string().c_str(), "pdf");
    if (!std::filesystem::is_regular_file(pdfPath) ||
        std::filesystem::file_size(pdfPath) == 0)
      throw std::runtime_error("Cannot export canvas: " + pdfPath.string());
  }
}

}  // namespace zllstack

// ============================================================
// 6. Main entry point: normalization and automatic plot production
// ============================================================

void h_stack_Zll(const char* dataFileName,
                 const char* mcFileName,
                 double lumi_pb,
                 double xsec_pb,
                 double nuclearScaling,
                 const char* outputFileName = "stack_plots.root",
                 bool exportPDF = false,
                 const char* yieldReferenceMCFileName = "") {
  // 6.1. Initialize plotting style and open the analysis files.
  using namespace zllstack;
  setTDRStyle();
  gStyle->SetErrorX(0.0);

  TFile dataFile(dataFileName, "READ");
  TFile mcFile(mcFileName, "READ");
  if (dataFile.IsZombie() || mcFile.IsZombie() ||
      dataFile.TestBit(TFile::kRecovered) || mcFile.TestBit(TFile::kRecovered))
    throw std::runtime_error("Cannot open intact input files");
  checkConfiguration(dataFile, mcFile);

  // 6.2. Calculate the inclusive MC normalization once per sample.
  // Absolute normalization: lumi in pb^-1, NN cross section in pb.
  // Keep the generator-weight denominator inclusive.
  auto* sumWeights = mcFile.Get<TParameter<double>>("Metadata/sumGenWeights");
  if (!sumWeights)
    throw std::runtime_error("Missing normalization metadata");

  const auto sumGenWeights = sumWeights->GetVal();
  if (!std::isfinite(sumGenWeights) || sumGenWeights <= 0.0)
    throw std::runtime_error("Invalid sum of generator weights");

  if (!std::isfinite(lumi_pb) || lumi_pb <= 0.0 ||
      !std::isfinite(xsec_pb) || xsec_pb <= 0.0 ||
      !std::isfinite(nuclearScaling) || nuclearScaling <= 0.0)
    throw std::runtime_error("Invalid luminosity, cross section or nuclear scaling");

  const auto scale = lumi_pb * xsec_pb * nuclearScaling / sumGenWeights;
  if (!std::isfinite(scale) || scale <= 0.0)
    throw std::runtime_error("Invalid normalization factor");

  std::cout << "Luminosity [pb^-1]: " << lumi_pb << "\n"
            << "Cross section [pb]: " << xsec_pb << "\n"
            << "Nuclear scaling: " << nuclearScaling << "\n"
            << "Sum gen weights: " << sumGenWeights << "\n"
            << "MC scale factor: " << scale << std::endl;

  // 6.3. Discover yield histograms and prepare the output file.
  // Do not accidentally overwrite an input file with RECREATE.
  const auto sameFile = [&](const char* input) {
    std::error_code ec;
    return std::string(input) == outputFileName ||
           std::filesystem::equivalent(input, outputFileName, ec);
  };
  const bool yieldMatched = yieldReferenceMCFileName && *yieldReferenceMCFileName;
  if (sameFile(dataFileName) || sameFile(mcFileName) ||
      (yieldMatched && sameFile(yieldReferenceMCFileName)))
    throw std::runtime_error("Output file must differ from all inputs");

  CentralityYieldFactors yieldFactors;
  if (yieldMatched) {
    TDirectory::TContext context;
    TFile reference(yieldReferenceMCFileName, "READ");
    if (reference.IsZombie() || reference.TestBit(TFile::kRecovered))
      throw std::runtime_error("Cannot open intact yield-match MC reference");
    checkConfiguration(dataFile, reference);
    yieldFactors = deriveYieldMatchFactors(mcFile, reference, sumGenWeights);
  }

  std::vector<std::string> histPaths;
  collectHistograms(&dataFile, "", histPaths);
  if (histPaths.empty())
    throw std::runtime_error("No one-dimensional yield histograms found");

  std::cout << "Discovered " << histPaths.size() << " histograms" << std::endl;

  TFile outputFile(outputFileName, "RECREATE");
  if (outputFile.IsZombie())
    throw std::runtime_error("Cannot create output file");
  if (yieldMatched) {
    auto* metadata = outputFile.mkdir("Metadata");
    if (!metadata)
      throw std::runtime_error("Cannot create yield-match metadata");
    TDirectory::TContext context(metadata);
    TNamed("comparisonMode", "centrality-yield-matched uncorrected MC").Write();
    TNamed("yieldMatchBaselineMC", mcFileName).Write();
    TNamed("yieldMatchReferenceMC", yieldReferenceMCFileName).Write();
    TNamed("yieldMatchAnchor", yieldMatchAnchor).Write();
    TNamed("yieldMatchUncertainty", "fixed yield factors; MC statistical errors scaled by the factors").Write();
    for (const auto& [stage, factor] : yieldFactors)
      TParameter<double>(("yieldMatchFactor_" + stage).c_str(), factor).Write();
  }

  // Keep the PDF tree next to the ROOT output, with a separate name for
  // each comparison. Mirror the full ROOT histogram paths below it.
  std::filesystem::path pdfDirectory;
  if (exportPDF) {
    const std::filesystem::path rootPath(outputFileName);
    pdfDirectory = rootPath.parent_path() / (rootPath.stem().string() + "_pdf");
    std::filesystem::create_directories(pdfDirectory);
    std::cout << "PDF output directory: " << pdfDirectory.string() << std::endl;
  }

  const auto label = collisionLabel(dataFile, lumi_pb);
  const auto mcWeight = readMetadata(mcFile, "eventWeight");
  const bool centralityDependentRhoVz = mcWeight == "generator weight * rho * vz (by centrality)";
  const bool inclusiveRhoNormalization = centralityDependentRhoVz &&
      readMetadata(mcFile, "rhoNormalization") == "inclusive";
  const char* mcLabel =
      yieldMatched ? "DY (yield matched)" :
      inclusiveRhoNormalization ? "DY (#rho incl. norm., v_{z})" :
      centralityDependentRhoVz ? "DY (#rho, v_{z} by centrality)" :
      mcWeight == "generator weight * centrality" ? "DY (centrality)" :
      mcWeight == "generator weight * centrality * vz" ? "DY (centrality, v_{z})" :
      mcWeight == "generator weight * centrality * rho * vz" ? "DY (centrality, #rho, v_{z})" :
      mcWeight == "generator weight * rho * vz" ? "DY (#rho, v_{z})" : "DY";
  bool warnedMissingSelections = false;
  std::set<std::string> incompatibleSelections;

  // 6.4. Match, validate, normalize and draw each histogram.
  unsigned int nPlots = 0;
  for (const auto& histPath : histPaths) {
    auto* h_data = dataFile.Get<TH1>(histPath.c_str());
    auto* h_mc = mcFile.Get<TH1>(histPath.c_str());

    if (!h_data || !h_mc) {
      std::cerr << "WARNING: Missing histogram: " << histPath << std::endl;
      continue;
    }
    if (!compatibleBinning(*h_data, *h_mc)) {
      std::cerr << "WARNING: Incompatible binning: " << histPath << std::endl;
      continue;
    }

    // Verify that the analyzer-level selection metadata agrees.
    const auto slash = histPath.find_last_of('/');
    const auto directory = slash == std::string::npos ? "" : histPath.substr(0, slash);
    if (incompatibleSelections.count(directory))
      continue;

    const auto dataSelections = readSelections(dataFile, directory);
    const auto mcSelections = readSelections(mcFile, directory);
    if (dataSelections && mcSelections && *dataSelections != *mcSelections) {
      std::cerr << "WARNING: Incompatible selections; skipping directory: "
                << directory << std::endl;
      incompatibleSelections.insert(directory);
      continue;
    }
    if ((!dataSelections || !mcSelections) && !warnedMissingSelections) {
      std::cerr << "WARNING: Missing selection metadata; cannot verify all selection lists"
                << std::endl;
      warnedMissingSelections = true;
    }

    // Only show selections that are known to be shared by both samples.
    // Older files remain readable, but no unverified cuts are asserted.
    const SelectionList selections =
        dataSelections && mcSelections ? *dataSelections : SelectionList{};

    // Signed generator weights require the stored sum of squared weights.
    // ROOT cannot reconstruct those variances from the bin contents alone.
    if (h_mc->GetSumw2N() == 0) {
      std::cerr << "WARNING: Missing MC Sumw2; skipping histogram: "
                << histPath << std::endl;
      continue;
    }

    // Keep the generator denominator inclusive; optionally apply a fixed
    // comparison-only factor to each disjoint centrality class first.
    std::unique_ptr<TH1> matchedMC;
    if (yieldMatched) {
      matchedMC = yieldMatchedHistogram(mcFile, histPath, *h_mc, yieldFactors);
      if (!matchedMC) {
        std::cerr << "WARNING: Cannot reconstruct yield-matched histogram; skipping: "
                  << histPath << std::endl;
        continue;
      }
      h_mc = matchedMC.get();
    }
    h_mc->Scale(scale);
    if (std::string(h_data->GetName()) == "h_mass_os")
      printMassYields(*h_data, *h_mc, histPath);

    const auto pdfPath = exportPDF ? pdfDirectory / (histPath + ".pdf") : std::filesystem::path{};
    const char* plotMCLabel = (centralityDependentRhoVz || yieldMatched) &&
        histPath.rfind("Cen80_100/", 0) == 0
        ? "DY" : mcLabel;
    drawStack(h_data, h_mc, getOutputDirectory(&outputFile, histPath),
              label, selections, plotMCLabel, pdfPath);
    ++nPlots;
  }

  // 6.5. Close the output file and report the plotting summary.
  outputFile.Close();
  std::cout << "Produced " << nPlots << " / " << histPaths.size()
            << " canvases in " << outputFileName << std::endl;
  if (exportPDF)
    std::cout << "Exported " << nPlots << " PDFs in " << pdfDirectory.string() << std::endl;
}

// ============================================================
// 7. Configuration-based entry point
// ============================================================

// Keep the explicit-argument interface above for ad hoc comparisons.
// A named profile supplies the same inputs from StackConfig_Zll.h.
void h_stack_Zll(const char* configuration,
                 const char* outputFileName = nullptr,
                 bool exportPDF = false,
                 const char* yieldReferenceMCFileName = "") {
  using namespace zllstack;

  const auto stackConfigurations = loadStackConfigurations();
  const auto it = stackConfigurations.find(configuration);
  if (it == stackConfigurations.end()) {
    std::cerr << "Available stacking configurations:" << std::endl;
    for (const auto& entry : stackConfigurations)
      std::cerr << "  " << entry.first << std::endl;
    throw std::runtime_error(std::string("Unknown stacking configuration: ") + configuration);
  }

  const auto& config = it->second;

  // Until multi-sample drawing is implemented, reject unsupported profiles
  // explicitly rather than silently dropping backgrounds or mislabelling them.
  if (config.mcSamples.size() != 1 || config.mcSamples.front().label != "DY")
    throw std::runtime_error("The current stack supports exactly one DY sample");

  const auto& sample = config.mcSamples.front();
  std::cout << "Stacking configuration: " << configuration << std::endl;
  h_stack_Zll(config.dataFileName.c_str(),
              sample.fileName.c_str(),
              config.lumi_pb,
              sample.xsec_pb,
              config.nuclearScaling,
              outputFileName ? outputFileName : config.outputFileName.c_str(),
              exportPDF, yieldReferenceMCFileName);
}

