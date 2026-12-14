// Preliminary absolute-normalized Data/DY comparisons for the Zll analyzer.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "TCanvas.h"
#include "TFile.h"
#include "TH1.h"
#include "THStack.h"
#include "TLegend.h"
#include "TParameter.h"

namespace zllstack {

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

void drawStack(TH1* h_data, TH1* h_mc, const char* outputPath) {
  h_data->SetMarkerStyle(20);
  h_data->SetMarkerColor(kBlack);
  h_data->SetLineColor(kBlack);

  h_mc->SetFillColor(kAzure - 9);
  h_mc->SetLineColor(kBlack);

  THStack stack("stack", "");
  stack.Add(h_mc);

  TLegend legend(0.65, 0.75, 0.88, 0.88);
  legend.SetBorderSize(0);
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
  canvas.SaveAs(outputPath);
}

}  // namespace zllstack

void h_stack_Zll(const char* dataFileName,
                 const char* mcFileName,
                 double lumi_pb,
                 double xsec_pb,
                 double nuclearScaling) {
  using namespace zllstack;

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

  const char* histPath = "Cen0_100/Z/LeptonSelection/h_mass_os";
  auto* h_data = dataFile.Get<TH1>(histPath);
  auto* h_mc = mcFile.Get<TH1>(histPath);
  if (!h_data || !h_mc)
    throw std::runtime_error("Missing input histogram");
  if (!compatibleBinning(*h_data, *h_mc))
    throw std::runtime_error("Incompatible histogram binning");

  h_mc->Scale(scale);
  printMassYields(*h_data, *h_mc, histPath);
  drawStack(h_data, h_mc, "stack_mass_os.pdf");
}
