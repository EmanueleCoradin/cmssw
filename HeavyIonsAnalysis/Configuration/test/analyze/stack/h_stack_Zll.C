// Preliminary absolute-normalized Data/DY comparisons for the Zll analyzer.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TClass.h"
#include "TColor.h"
#include "TDirectory.h"
#include "TFile.h"
#include "TH1.h"
#include "THStack.h"
#include "TLegend.h"
#include "TKey.h"
#include "TParameter.h"
#include "tdrstyle.C"

namespace zllstack {

// Process colours follow the pinned Trieste Zmm stack.
constexpr const char* dyColor = "#e42536";
constexpr const char* ttColor = "#5790fc";
constexpr const char* dibosonColor = "#9c9ca1";
constexpr const char* otherColor = "#f89c20";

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

void drawStack(TH1* h_data, TH1* h_mc, TDirectory* outputDir) {
  h_data->SetMarkerStyle(20);
  h_data->SetMarkerSize(1.0);
  h_data->SetMarkerColor(kBlack);
  h_data->SetLineColor(kBlack);

  h_mc->SetFillColor(TColor::GetColor(dyColor));
  h_mc->SetFillStyle(1001);
  h_mc->SetLineColor(h_mc->GetFillColor());

  THStack stack("stack", "");
  stack.Add(h_mc);

  TLegend legend(0.70, 0.75, 0.95, 0.88);
  legend.SetBorderSize(0);
  legend.SetFillStyle(0);
  legend.SetTextFont(42);
  legend.SetTextSize(0.035);
  legend.AddEntry(h_data, "Data", "lep");
  legend.AddEntry(h_mc, "DY", "f");

  TCanvas canvas(h_data->GetName(), "", 800, 700);
  stack.Draw("HIST");
  stack.GetXaxis()->SetTitle(h_data->GetXaxis()->GetTitle());
  stack.GetYaxis()->SetTitle(h_data->GetYaxis()->GetTitle());

  // Include negative weighted bins and the data statistical errors.
  double yMax = 0.0;
  double yMin = 0.0;
  for (int i = 1; i <= h_data->GetNbinsX(); ++i) {
    yMax = std::max({yMax, h_data->GetBinContent(i) + h_data->GetBinError(i),
                     h_mc->GetBinContent(i)});
    yMin = std::min({yMin, h_data->GetBinContent(i) - h_data->GetBinError(i),
                     h_mc->GetBinContent(i)});
  }
  stack.SetMaximum(yMax > 0.0 ? 1.3 * yMax : 1.0);
  stack.SetMinimum(1.15 * yMin);

  h_data->Draw("E1 SAME");
  legend.Draw();
  canvas.Modified();
  canvas.Update();
  TDirectory::TContext context(outputDir);
  if (canvas.Write() <= 0)
    throw std::runtime_error("Cannot write canvas: " + std::string(canvas.GetName()));
}

}  // namespace zllstack

void h_stack_Zll(const char* dataFileName,
                 const char* mcFileName,
                 double lumi_pb,
                 double xsec_pb,
                 double nuclearScaling,
                 const char* outputFileName = "stack_plots.root") {
  using namespace zllstack;
  setTDRStyle();
  gStyle->SetErrorX(0.0);

  TFile dataFile(dataFileName, "READ");
  TFile mcFile(mcFileName, "READ");
  if (dataFile.IsZombie() || mcFile.IsZombie())
    throw std::runtime_error("Cannot open input files");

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

  // Do not accidentally overwrite an input file with RECREATE.
  const auto sameFile = [&](const char* input) {
    std::error_code ec;
    return std::string(input) == outputFileName ||
           std::filesystem::equivalent(input, outputFileName, ec);
  };
  if (sameFile(dataFileName) || sameFile(mcFileName))
    throw std::runtime_error("Output file must differ from both inputs");

  std::vector<std::string> histPaths;
  collectHistograms(&dataFile, "", histPaths);
  if (histPaths.empty())
    throw std::runtime_error("No one-dimensional yield histograms found");

  std::cout << "Discovered " << histPaths.size() << " histograms" << std::endl;

  TFile outputFile(outputFileName, "RECREATE");
  if (outputFile.IsZombie())
    throw std::runtime_error("Cannot create output file");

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

    // One inclusive normalization factor for all centralities and stages.
    h_mc->Scale(scale);
    if (std::string(h_data->GetName()) == "h_mass_os")
      printMassYields(*h_data, *h_mc, histPath);

    drawStack(h_data, h_mc, getOutputDirectory(&outputFile, histPath));
    ++nPlots;
  }

  outputFile.Close();
  std::cout << "Produced " << nPlots << " / " << histPaths.size()
            << " canvases in " << outputFileName << std::endl;
}
