// Diagnostic transfer of Raffaele's original PbPb23 muon-derived rho/vz weights.
// No event-loop changes, fitting, normalization of the weights, or forest access.
#include "derive_weights_Zll.C"

#include <array>
#include <vector>
#include "TCanvas.h"
#include "TLegend.h"
#include "TPad.h"
#include "TStyle.h"

namespace zllraffaele {
using H3 = std::unique_ptr<TH3D>;
using H1 = std::unique_ptr<TH1D>;

H3 copyJoint(const TH3D& h, const char* name) {
  H3 result(static_cast<TH3D*>(h.Clone(name)));
  result->SetDirectory(nullptr);
  return result;
}

double total(const TH3D& h) {
  return h.Integral(0, h.GetNbinsX()+1, 0, h.GetNbinsY()+1, 0, h.GetNbinsZ()+1);
}

double total(const TH1D& h) {
  return h.Integral(0, h.GetNbinsX()+1);
}

H1 project(TH3D& h, int axis, const std::string& name) {
  TH1D* p = axis == 0 ? h.ProjectionX(name.c_str(), 0, h.GetNbinsY()+1, 0, h.GetNbinsZ()+1, "e")
           : axis == 1 ? h.ProjectionY(name.c_str(), 0, h.GetNbinsX()+1, 0, h.GetNbinsZ()+1, "e")
                       : h.ProjectionZ(name.c_str(), 0, h.GetNbinsX()+1, 0, h.GetNbinsY()+1, "e");
  H1 result(p);
  result->SetDirectory(nullptr);
  return result;
}

H1 readWeight(const std::string& filename, const char* name) {
  TDirectory::TContext context;
  TFile f(filename.c_str(), "READ");
  if (f.IsZombie() || f.TestBit(TFile::kRecovered))
    throw std::runtime_error("Cannot open reference weight file: " + filename);
  return zllweights::cloneHistogram(zllweights::require<TH1D>(f, name), name);
}

void checkRegion(const TH3D& h, int lo, int hi) {
  if (!h.GetSumw2N()) throw std::runtime_error("Missing joint Sumw2");
  const auto* z = h.GetZaxis();
  for (int iz = 0; iz <= h.GetNbinsZ()+1; ++iz) {
    if (iz > 0 && iz <= h.GetNbinsZ() &&
        z->GetBinLowEdge(iz) >= lo && z->GetBinUpEdge(iz) <= hi) continue;
    for (int ix = 0; ix <= h.GetNbinsX()+1; ++ix)
      for (int iy = 0; iy <= h.GetNbinsY()+1; ++iy) {
        const int bin = h.GetBin(ix, iy, iz);
        if (h.GetBinContent(bin) != 0 || h.GetBinError(bin) != 0)
          throw std::runtime_error("Unexpected entries outside centrality interval");
      }
  }
}

struct Region {
  H3 data, before, rho, final;
};

void plots(Region& r, TFile& output, const std::string& region,
           const std::string& stage, const std::string& pdfDir,
           double dataBaseline, double mcBaseline) {
  auto* dir = output.mkdir(region.c_str());
  if (!dir) throw std::runtime_error("Cannot create " + region);
  dir->cd();
  const std::array<TH3D*,4> h = {r.data.get(), r.before.get(), r.rho.get(), r.final.get()};
  const std::array<const char*,4> tags = {"data", "mc_before", "mc_after_rho", "mc_after_rho_vz"};
  const std::array<const char*,4> labels = {"Data", "DY unweighted", "DY + #rho (#mu#mu)", "DY + #rho, v_{z} (#mu#mu)"};
  const std::array<int,4> colors = {kBlack, kGray+2, kBlue+1, kRed+1};
  const std::array<const char*,3> variables = {"rho", "vz", "centrality"};
  for (int i = 0; i < 4; ++i) {
    h[i]->Write((std::string("h3_") + tags[i]).c_str());
    TParameter<double>((std::string("sum_") + tags[i]).c_str(), total(*h[i])).Write();
  }
  std::cout << region << " " << stage << ": data=" << total(*r.data)
            << ", raw MC=" << total(*r.before)
            << ", after rho=" << total(*r.rho)
            << ", after rho/vz=" << total(*r.final) << "\n";
  if (!(dataBaseline > 0 && mcBaseline > 0))
    throw std::runtime_error("Nonpositive original 0-80% baseline");
  for (int axis = 0; axis < 3; ++axis) {
    std::array<H1,4> raw, shape, fixed;
    for (int i = 0; i < 4; ++i) {
      const auto name = std::string("h_") + variables[axis] + "_" + tags[i];
      raw[i] = project(*h[i], axis, name+"_raw");
      raw[i]->Write();
      const double sum = total(*raw[i]);
      if (!std::isfinite(sum) || sum <= 0)
        throw std::runtime_error("Nonpositive or nonfinite projection: " + name);
      shape[i] = zllweights::cloneHistogram(*raw[i], name.c_str());
      shape[i]->Scale(1.0/sum);
      shape[i]->GetYaxis()->SetTitle("Fraction of events per bin");
      shape[i]->Write();
      fixed[i] = zllweights::cloneHistogram(*raw[i], (name+"_fixedNorm").c_str());
      fixed[i]->Scale(1.0/(i == 0 ? dataBaseline : mcBaseline));
      fixed[i]->GetYaxis()->SetTitle("Fraction of original 0-80% sample per bin");
      fixed[i]->Write();
    }
    const std::string name = region + "_" + variables[axis];
    TCanvas canvas(name.c_str(), name.c_str(), 1200, 550);
    canvas.Divide(2,1);
    // Keep the legends alive until after writing/printing the canvas.
    std::array<std::unique_ptr<TLegend>,2> legends;
    for (int panel = 0; panel < 2; ++panel) {
      canvas.cd(panel+1);
      gPad->SetLeftMargin(0.14);
      gPad->SetRightMargin(0.04);
      gPad->SetTicks();
      auto& hs = panel == 0 ? shape : fixed;
      double ymin = 0, ymax = 0;
      for (int i = 0; i < 4; ++i) {
        hs[i]->SetStats(false);
        hs[i]->SetLineColor(colors[i]);
        hs[i]->SetMarkerColor(colors[i]);
        hs[i]->SetLineWidth(2);
        hs[i]->SetMarkerStyle(20+i);
        hs[i]->SetMarkerSize(0.65);
        for (int b = 1; b <= hs[i]->GetNbinsX(); ++b) {
          ymin = std::min(ymin, hs[i]->GetBinContent(b)-hs[i]->GetBinError(b));
          ymax = std::max(ymax, hs[i]->GetBinContent(b)+hs[i]->GetBinError(b));
        }
      }
      hs[0]->SetTitle((region + " / " + stage + (panel == 0 ? " (shape)" : " (fixed normalization)")).c_str());
      hs[0]->SetMinimum(ymin < 0 ? 1.15*ymin : 0);
      hs[0]->SetMaximum(ymax > 0 ? 1.40*ymax : 1);
      hs[0]->Draw("E1");
      for (int i = 1; i < 4; ++i) hs[i]->Draw("HIST SAME");
      hs[0]->Draw("E1 SAME");
      legends[panel] = std::make_unique<TLegend>(0.48,0.68,0.95,0.90);
      legends[panel]->SetBorderSize(0);
      legends[panel]->SetFillStyle(0);
      for (int i = 0; i < 4; ++i)
        legends[panel]->AddEntry(hs[i].get(), labels[i], i == 0 ? "lep" : "l");
      legends[panel]->Draw();
      gPad->RedrawAxis();
    }
    dir->cd();
    canvas.Write();
    canvas.SaveAs((pdfDir + "/" + name + ".pdf").c_str());
  }
}
} // namespace zllraffaele

void test_raffaele_weights_Zll(const char* dataFileName,
                               const char* mcFileName,
                               const char* referenceWeightsDirectory,
                               const char* outputFileName = "raffaele_weights_closure.root",
                               const char* zStage = "PtSelection") {
  using namespace zllraffaele;
  using namespace zllweights;
  const std::string stage = zStage;
  if (stage != "PtSelection" && stage != "MassSelection")
    throw std::runtime_error("Use PtSelection (reference selection) or MassSelection (extrapolation)");
  const auto sameOutput = [&](const std::string& input) {
    std::error_code ec;
    return input == outputFileName || std::filesystem::equivalent(input, outputFileName, ec);
  };
  if (sameOutput(dataFileName) || sameOutput(mcFileName))
    throw std::runtime_error("Output must differ from inputs");
  TFile data(dataFileName, "READ"), mc(mcFileName, "READ");
  if (data.IsZombie() || mc.IsZombie() || data.TestBit(TFile::kRecovered) || mc.TestBit(TFile::kRecovered))
    throw std::runtime_error("Cannot open intact analysis files");
  if (metadata(data,"collisionType") != "PbPb23" || metadata(data,"leptonChannel") != "electron")
    throw std::runtime_error("This diagnostic is for PbPb23 electrons");
  const std::array<std::string,2> names = {"Cen0_30", "Cen30_80"};
  std::array<Region,2> regions;
  std::vector<std::pair<std::string,H1>> payloads;
  for (int i = 0; i < 2; ++i) {
    const auto directory = names[i]+"/Z/"+stage;
    checkInputs(data, mc, directory);
    const auto jointPath = directory + "/h3_avg_rho_vs_vz_vs_centrality";
    auto& d = require<TH3D>(data,jointPath);
    auto& m = require<TH3D>(mc,jointPath);
    checkAxis(*d.GetXaxis(),*m.GetXaxis());
    checkAxis(*d.GetYaxis(),*m.GetYaxis());
    checkAxis(*d.GetZaxis(),*m.GetZaxis());
    checkRegion(d, i == 0 ? 0 : 30, i == 0 ? 30 : 80);
    checkRegion(m, i == 0 ? 0 : 30, i == 0 ? 30 : 80);
    const std::string base = referenceWeightsDirectory;
    const auto rhoPath = base+"/rho_weights_1/weight_HI_rho_"+names[i]+"_ptZ40_Inf.root";
    const auto vzPath = base+"/vz_weights_2/weight_HI_vz_"+names[i]+"_ptZ40_Inf.root";
    if (sameOutput(rhoPath) || sameOutput(vzPath)) throw std::runtime_error("Output overlaps payload");
    auto rho = readWeight(rhoPath,"h_weight_rho");
    auto vz = readWeight(vzPath,"h_weight_vz");
    auto& r = regions[i];
    r.data = copyJoint(d,"data");
    r.before = copyJoint(m,"mc_before");
    // Use original payload bins including flows; require exact aligned bin edges.
    // No rescaling, clipping, or derivation of weights from the electron sample.
    r.rho = reweightJoint(*r.before,*rho,WeightAxis::Rho,"mc_after_rho");
    r.final = reweightJoint(*r.rho,*vz,WeightAxis::Vertex,"mc_after_rho_vz");
    payloads.emplace_back(rhoPath,std::move(rho));
    payloads.emplace_back(vzPath,std::move(vz));
  }
  Region combined;
  combined.data = copyJoint(*regions[0].data,"data_0_80");
  combined.before = copyJoint(*regions[0].before,"mc_before_0_80");
  combined.rho = copyJoint(*regions[0].rho,"mc_after_rho_0_80");
  combined.final = copyJoint(*regions[0].final,"mc_after_rho_vz_0_80");
  if (!combined.data->Add(regions[1].data.get()) || !combined.before->Add(regions[1].before.get()) ||
      !combined.rho->Add(regions[1].rho.get()) || !combined.final->Add(regions[1].final.get()))
    throw std::runtime_error("Cannot combine disjoint centrality regions");
  const double dataBaseline = total(*combined.data), mcBaseline = total(*combined.before);
  const auto pdfDir = std::filesystem::path(outputFileName).replace_extension("").string()+"_pdf";
  std::filesystem::create_directories(pdfDir);
  TFile output(outputFileName,"RECREATE");
  if (output.IsZombie()) throw std::runtime_error("Cannot create output");
  auto* meta = output.mkdir("Metadata");
  meta->cd();
  TNamed("referenceCommit","24818506602796f751e8665cd31aca601e06f1cb").Write();
  TNamed("referenceChannel","muon").Write();
  TNamed("targetChannel","electron").Write();
  TNamed("stage",stage.c_str()).Write();
  TNamed("dataFile",dataFileName).Write();
  TNamed("mcFile",mcFileName).Write();
  TNamed("correctionOrder","reference rho then reference vz; separate 0-30 and 30-80 payloads").Write();
  TNamed("uncertainty","Fixed lookup weights; MC Sumw2; no weight or normalization covariance").Write();
  TNamed("normalization","shape plots normalized independently; fixedNorm uses original 0-80 data/MC totals separately; raw projections preserved").Write();
  for (size_t i = 0; i < payloads.size(); ++i) {
    const auto name = std::string(payloads[i].second->GetName())+"_"+names[i/2];
    TNamed((name+"_source").c_str(),payloads[i].first.c_str()).Write();
    payloads[i].second->Write(name.c_str());
  }
  gStyle->SetOptStat(0);
  for (int i = 0; i < 2; ++i)
    plots(regions[i],output,names[i],stage,pdfDir,dataBaseline,mcBaseline);
  plots(combined,output,"Cen0_80",stage,pdfDir,dataBaseline,mcBaseline);
  output.Close();
  std::cout << "Wrote " << outputFileName << " and " << pdfDir << "/\n";
}
