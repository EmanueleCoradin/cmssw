// Common Z -> ll analysis for pp and PbPb collisions.
// Incremental development based on the original Trieste Z -> mu mu analysis.
// Authors: Emanuele Coradin, Raffaele Delli Gatti
// Reference: cms-ts/cmssw at 24818506602796f751e8665cd31aca601e06f1cb
// Produces generator-weighted dilepton and jet selection diagnostics,
// optionally with PbPb rho and vertex shape corrections.
// The original full dimuon analysis is preserved in analyze_HI_TTreeReader_ZMM.C.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "TChain.h"
#include "TDirectory.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH2D.h"
#include "TH3D.h"
#include "TList.h"
#include "TLorentzVector.h"
#include "TMath.h"
#include "TNamed.h"
#include "TObjString.h"
#include "TParameter.h"
#include "TString.h"
#include "TTree.h"
#include "TTreeCache.h"
#include "TTreeReader.h"
#include "TTreeReaderArray.h"
#include "TTreeReaderValue.h"

#include "weights_MC/EventWeights.h"

// ============================================================
// Analysis data structures
// ============================================================

namespace zll {

// Ordered descriptions of the analysis-level selections for a directory.
using SelectionList = std::vector<std::string>;

void writeSelections(const SelectionList& selections) {
  TList list;
  list.SetOwner(kTRUE);
  for (const auto& selection : selections)
    list.Add(new TObjString(selection.c_str()));

  if (list.Write("Selections", TObject::kSingleKey) <= 0)
    throw std::runtime_error("Cannot write selection metadata");
}

// ------------------------------------------------------------
// Normalization set
// ------------------------------------------------------------

struct NormalizationInfo {
  Long64_t nEvents = 0;
  Long64_t nPositiveWeights = 0;
  Long64_t nNegativeWeights = 0;
  Long64_t nZeroWeights = 0;

  double sumGenWeights = 0.0;
  double sumGenWeights2 = 0.0;

  TH1D h_gen_weight;

  void book() {
    h_gen_weight.SetDirectory(nullptr);
    h_gen_weight.SetName("h_gen_weight");
    h_gen_weight.SetTitle(";Generator weight;Events");
    // Use fixed, identical bin edges so independently processed shards can be merged.
    h_gen_weight.SetBins(20000, -10000.0, 10000.0);
  }

  void fill(double weight) {
    if (!std::isfinite(weight))
      throw std::runtime_error("Invalid generator weight");

    ++nEvents;

    sumGenWeights += weight;
    sumGenWeights2 += weight * weight;

    if (weight > 0)
      ++nPositiveWeights;
    else if (weight < 0)
      ++nNegativeWeights;
    else
      ++nZeroWeights;
    h_gen_weight.Fill(weight);
  }

  void write() const {
    TParameter<Long64_t>("nEvents", nEvents).Write();
    TParameter<Long64_t>("nPositiveWeights", nPositiveWeights).Write();
    TParameter<Long64_t>("nNegativeWeights", nNegativeWeights).Write();
    TParameter<Long64_t>("nZeroWeights", nZeroWeights).Write();

    TParameter<double>("sumGenWeights", sumGenWeights).Write();
    TParameter<double>("sumGenWeights2", sumGenWeights2).Write();

    h_gen_weight.Write();
  }
};

// ------------------------------------------------------------
// Lepton set
// ------------------------------------------------------------

// Lepton working-point reader.
struct WorkingPoint {
  std::unique_ptr<TTreeReaderArray<bool>> muon;
  std::unique_ptr<TTreeReaderArray<int>> electron;
};

// Lepton working-point diagnostic histograms.
struct WorkingPointHistograms{
  TH1D h_pass_eta;
  TH1D h_pass_pt;
};

// Single-lepton distributions, independent of the Z candidate selection.
struct LeptonHistograms {
  TH1D h_nlepton;
  TH1D h_lepton_pt;
  TH1D h_lepton_eta;
  TH1D h_lepton_phi;

  void book(const std::string& label, const std::string& name) {
    h_nlepton.SetDirectory(nullptr);
    h_nlepton.SetName("h_nlepton");
    h_nlepton.SetTitle(";Number of leptons;Events");
    h_nlepton.SetBins(20, -0.5, 19.5);

    h_lepton_pt.SetDirectory(nullptr);
    h_lepton_pt.SetName(("h_lepton_pt_" + label).c_str());
    h_lepton_pt.SetTitle((";p_{T}^{" + name + "} [GeV];Entries").c_str());
    h_lepton_pt.SetBins(50, 0, 100);

    h_lepton_eta.SetDirectory(nullptr);
    h_lepton_eta.SetName(("h_lepton_eta_" + label).c_str());
    h_lepton_eta.SetTitle((";#eta^{" + name + "};Entries").c_str());
    h_lepton_eta.SetBins(50, -2.5, 2.5);

    h_lepton_phi.SetDirectory(nullptr);
    h_lepton_phi.SetName(("h_lepton_phi_" + label).c_str());
    h_lepton_phi.SetTitle((";#phi^{" + name + "};Entries").c_str());
    h_lepton_phi.SetBins(64, -TMath::Pi(), TMath::Pi());
  }

  void fill(const TLorentzVector& p4, double eventWeight) {
    h_lepton_pt.Fill(p4.Pt(), eventWeight);
    h_lepton_eta.Fill(p4.Eta(), eventWeight);
    h_lepton_phi.Fill(p4.Phi(), eventWeight);
  }

  void write() {
    h_nlepton.Write();
    h_lepton_pt.Write();
    h_lepton_eta.Write();
    h_lepton_phi.Write();
  }
};

// ------------------------------------------------------------
// Z candidate histogram set
// ------------------------------------------------------------
// Dilepton distributions at successive Z candidate selection stages.
struct ZHistograms {
  TH1D h_mass_os;
  TH1D h_Z_pt_ll;
  TH1D h_Z_eta_ll;
  TH1D h_Z_phi_ll;

  // Event environment, conditional on the same Z selection as the mass and pT.
  // These diagnostics are currently needed only for the PbPb reweighting.
  bool hasPbPbDiagnostics = false;
  TH1D h_avg_rho;
  TH1D h_centrality;
  TH1D h_vz;
  TH2D h2_avg_rho_vs_centrality;
  TH2D h2_avg_rho_vs_vz;
  TH3D h3_avg_rho_vs_vz_vs_centrality;

  void book(const std::string& label, bool isPbPb) {
    h_mass_os.SetDirectory(nullptr);
    h_mass_os.SetName("h_mass_os");
    h_mass_os.SetTitle((";m_{" + label + "} [GeV];Events").c_str());
    h_mass_os.SetBins(100, 0, 200);

    h_Z_pt_ll.SetDirectory(nullptr);
    h_Z_pt_ll.SetName("h_Z_pt_ll");
    h_Z_pt_ll.SetTitle((";p_{T}^{" + label + "} [GeV];Events").c_str());
    h_Z_pt_ll.SetBins(30, 0, 300);

    h_Z_eta_ll.SetDirectory(nullptr);
    h_Z_eta_ll.SetName("h_Z_eta_ll");
    h_Z_eta_ll.SetTitle((";#eta^{" + label + "};Events").c_str());
    h_Z_eta_ll.SetBins(100, -5, 5);

    h_Z_phi_ll.SetDirectory(nullptr);
    h_Z_phi_ll.SetName("h_Z_phi_ll");
    h_Z_phi_ll.SetTitle((";#phi^{" + label + "};Events").c_str());
    h_Z_phi_ll.SetBins(64, -TMath::Pi(), TMath::Pi());

    hasPbPbDiagnostics = isPbPb;
    if (!hasPbPbDiagnostics)
      return;

    // Keep the existing rho and centrality binning. Use identical axes
    // in the marginal and joint histograms for exact binned reweighting.
    constexpr int nRhoBins = 50;
    constexpr double rhoMin = 0.0, rhoMax = 400.0;
    constexpr int nCentralityBins = 200;
    constexpr double centralityMin = 0.0, centralityMax = 100.0;
    constexpr int nVzBins = 60;
    constexpr double vzMin = -20.0, vzMax = 20.0;

    h_avg_rho.SetDirectory(nullptr);
    h_avg_rho.SetName("h_avg_rho");
    h_avg_rho.SetTitle(";<#rho> [GeV];Events");
    h_avg_rho.SetBins(nRhoBins, rhoMin, rhoMax);

    h_centrality.SetDirectory(nullptr);
    h_centrality.SetName("h_centrality");
    h_centrality.SetTitle(";Centrality [%];Events");
    h_centrality.SetBins(nCentralityBins, centralityMin, centralityMax);

    h_vz.SetDirectory(nullptr);
    h_vz.SetName("h_vz");
    h_vz.SetTitle(";v_{z} [cm];Events");
    h_vz.SetBins(nVzBins, vzMin, vzMax);

    // Rho is the X axis of all joint distributions.
    h2_avg_rho_vs_centrality.SetDirectory(nullptr);
    h2_avg_rho_vs_centrality.SetName("h2_avg_rho_vs_centrality");
    h2_avg_rho_vs_centrality.SetTitle(";<#rho> [GeV];Centrality [%];Events");
    h2_avg_rho_vs_centrality.SetBins(nRhoBins, rhoMin, rhoMax,
                                   nCentralityBins, centralityMin, centralityMax);

    h2_avg_rho_vs_vz.SetDirectory(nullptr);
    h2_avg_rho_vs_vz.SetName("h2_avg_rho_vs_vz");
    h2_avg_rho_vs_vz.SetTitle(";<#rho> [GeV];v_{z} [cm];Events");
    h2_avg_rho_vs_vz.SetBins(nRhoBins, rhoMin, rhoMax, nVzBins, vzMin, vzMax);

    // Full joint distribution for closure after rho and vertex reweighting.
    // Axis order: rho (X), vertex z (Y), centrality (Z).
    h3_avg_rho_vs_vz_vs_centrality.SetDirectory(nullptr);
    h3_avg_rho_vs_vz_vs_centrality.SetName("h3_avg_rho_vs_vz_vs_centrality");
    h3_avg_rho_vs_vz_vs_centrality.SetTitle(";<#rho> [GeV];v_{z} [cm];Centrality [%]");
    h3_avg_rho_vs_vz_vs_centrality.SetBins(nRhoBins, rhoMin, rhoMax,
                                        nVzBins, vzMin, vzMax,
                                        nCentralityBins, centralityMin, centralityMax);
  }

  void fill(const TLorentzVector& Z, double avgRho, double centrality,
            double vz, double eventWeight) {
    h_mass_os.Fill(Z.M(), eventWeight);
    h_Z_pt_ll.Fill(Z.Pt(), eventWeight);
    h_Z_eta_ll.Fill(Z.Eta(), eventWeight);
    h_Z_phi_ll.Fill(Z.Phi(), eventWeight);

    if (hasPbPbDiagnostics) {
      h_avg_rho.Fill(avgRho, eventWeight);
      h_centrality.Fill(centrality, eventWeight);
      h_vz.Fill(vz, eventWeight);
      h2_avg_rho_vs_centrality.Fill(avgRho, centrality, eventWeight);
      h2_avg_rho_vs_vz.Fill(avgRho, vz, eventWeight);
      h3_avg_rho_vs_vz_vs_centrality.Fill(avgRho, vz, centrality, eventWeight);
    }
  }

  void write() {
    h_mass_os.Write();
    h_Z_pt_ll.Write();
    h_Z_eta_ll.Write();
    h_Z_phi_ll.Write();

    if (hasPbPbDiagnostics) {
      h_avg_rho.Write();
      h_centrality.Write();
      h_vz.Write();
      h2_avg_rho_vs_centrality.Write();
      h2_avg_rho_vs_vz.Write();
      h3_avg_rho_vs_vz_vs_centrality.Write();
    }
  }
};

// ------------------------------------------------------------
// Jet histogram set
// ------------------------------------------------------------
// Common histogram set, reused at each stage and for each radius.
struct JetHistograms {
  TH1D h_njet;
  TH1D h_jet_rawpt;
  TH1D h_jet_pt;
  TH1D h_jet_eta;

  TH1D h_deltaR_Zj;
  TH1D h_deltaPhi_Zj;
  TH1D h_min_deltaR_lj;

  TH2D h2_jet_jec_factor_vs_rawpt;
  TH2D h2_jet_jec_factor_vs_eta;

  void book(int r) {
    h_njet.SetDirectory(nullptr);
    h_njet.SetName("h_njet");
    h_njet.SetTitle(Form("R = %.1f;Number of jets;Events", r / 10.));
    h_njet.SetBins(20, -0.5, 19.5);

    h_jet_rawpt.SetDirectory(nullptr);
    h_jet_rawpt.SetName("h_jet_rawpt");
    h_jet_rawpt.SetTitle(";Raw jet p_{T} [GeV];Jets");
    h_jet_rawpt.SetBins(100, 0, 300);

    h_jet_pt.SetDirectory(nullptr);
    h_jet_pt.SetName("h_jet_pt");
    h_jet_pt.SetTitle(";Jet p_{T} [GeV];Jets");
    h_jet_pt.SetBins(100, 0, 300);

    h_jet_eta.SetDirectory(nullptr);
    h_jet_eta.SetName("h_jet_eta");
    h_jet_eta.SetTitle(";Jet #eta;Jets");
    h_jet_eta.SetBins(50, -2.5, 2.5);

    h_deltaR_Zj.SetDirectory(nullptr);
    h_deltaR_Zj.SetName("h_deltaR_Zj");
    h_deltaR_Zj.SetTitle(";#Delta R_{Zj};Jets");
    h_deltaR_Zj.SetBins(60, 0, 6);

    h_deltaPhi_Zj.SetDirectory(nullptr);
    h_deltaPhi_Zj.SetName("h_deltaPhi_Zj");
    h_deltaPhi_Zj.SetTitle(";#Delta#phi_{Zj};Jets");
    h_deltaPhi_Zj.SetBins(64, 0, TMath::Pi());

    h_min_deltaR_lj.SetDirectory(nullptr);
    h_min_deltaR_lj.SetName("h_min_deltaR_lj");
    h_min_deltaR_lj.SetTitle(";min #Delta R_{lj};Jets");
    h_min_deltaR_lj.SetBins(60, 0, 6);

    h2_jet_jec_factor_vs_rawpt.SetDirectory(nullptr);
    h2_jet_jec_factor_vs_rawpt.SetName("h2_jet_jec_factor_vs_rawpt");
    h2_jet_jec_factor_vs_rawpt.SetTitle(";Raw jet p_{T} [GeV];C_{forest};Jets");
    h2_jet_jec_factor_vs_rawpt.SetBins(100, 0, 300, 200, 0, 3);

    h2_jet_jec_factor_vs_eta.SetDirectory(nullptr);
    h2_jet_jec_factor_vs_eta.SetName("h2_jet_jec_factor_vs_eta");
    h2_jet_jec_factor_vs_eta.SetTitle(";Jet #eta;C_{forest};Jets");
    h2_jet_jec_factor_vs_eta.SetBins(50, -2.5, 2.5, 200, 0, 3);
  }

  // Fill one entry per jet. Multiplicity is filled once per event.
  void fill(float rawpt, float pt, float eta, double deltaR_Zj,
            double deltaPhi_Zj, double minDeltaR, double eventWeight) {
    h_jet_rawpt.Fill(rawpt, eventWeight);
    h_jet_pt.Fill(pt, eventWeight);
    h_jet_eta.Fill(eta, eventWeight);
    h_deltaR_Zj.Fill(deltaR_Zj, eventWeight);
    h_deltaPhi_Zj.Fill(deltaPhi_Zj, eventWeight);
    h_min_deltaR_lj.Fill(minDeltaR, eventWeight);

    // Effective forest-level JEC (pt is the stored PAT momentum).
    if (rawpt > 0) {
      const auto c_forest = pt / rawpt;
      h2_jet_jec_factor_vs_rawpt.Fill(rawpt, c_forest, eventWeight);
      h2_jet_jec_factor_vs_eta.Fill(eta, c_forest, eventWeight);
    }
  }

  void write() {
    h_njet.Write();
    h_jet_rawpt.Write();
    h_jet_pt.Write();
    h_jet_eta.Write();
    h_deltaR_Zj.Write();
    h_deltaPhi_Zj.Write();
    h_min_deltaR_lj.Write();
    h2_jet_jec_factor_vs_rawpt.Write();
    h2_jet_jec_factor_vs_eta.Write();
  }
};

// One set of branch readers per radius
struct JetCollection {
  // Declare first so the reader outlives all its branch proxies.
  // In matching mode avoid ambiguous leaf counters across friend trees.
  std::unique_ptr<TTreeReader> reader;
  std::unique_ptr<TTreeReaderValue<Int_t>> nref;
  std::unique_ptr<TTreeReaderArray<Float_t>> rawpt; // Before PAT-level JEC
  std::unique_ptr<TTreeReaderArray<Float_t>> pt;    // After PAT-level JEC
  std::unique_ptr<TTreeReaderArray<Float_t>> eta;
  std::unique_ptr<TTreeReaderArray<Float_t>> phi;
  // Optional MC-only leading recoil diagnostic.
  std::unique_ptr<TTreeReaderValue<Int_t>> ngen;
  std::unique_ptr<TTreeReaderArray<Float_t>> genpt, geneta, genphi;
};

// Conditional on the reconstructed Z selection, not a truth-Z efficiency.
struct JetMatchingHistograms {
  TH3D h3_gen_pt_total_vs_cen_vs_rho;
  TH3D h3_gen_pt_matched_vs_cen_vs_rho;

  void book() {
    h3_gen_pt_total_vs_cen_vs_rho.SetName("h3_gen_pt_total_vs_cen_vs_rho");
    h3_gen_pt_matched_vs_cen_vs_rho.SetName("h3_gen_pt_matched_vs_cen_vs_rho");
    for (auto* h : {&h3_gen_pt_total_vs_cen_vs_rho, &h3_gen_pt_matched_vs_cen_vs_rho}) {
      h->SetDirectory(nullptr);
      h->SetTitle(";Leading gen recoil p_{T} [GeV];Centrality [%];<#rho> [GeV]");
      h->SetBins(30, 0, 300, 20, 0, 100, 50, 0, 400);
      h->Sumw2();
    }
  }

  void fill(double pt, double centrality, double rho, bool matched, double weight) {
    h3_gen_pt_total_vs_cen_vs_rho.Fill(pt, centrality, rho, weight);
    if (matched)
      h3_gen_pt_matched_vs_cen_vs_rho.Fill(pt, centrality, rho, weight);
  }

  void write() {
    h3_gen_pt_total_vs_cen_vs_rho.Write();
    h3_gen_pt_matched_vs_cen_vs_rho.Write();
  }
};

struct JetCollectionHistograms {
  std::map<std::string, JetHistograms> histograms;
  ZHistograms zAfterRecoil;
  std::unique_ptr<JetMatchingHistograms> matching;
};

struct CentralityHistograms {
  // Event-level distributions
  TH1D h_avg_rho;
  TH1D h_centrality;

  // Lepton working-point diagnostics
  TH1D h_total_eta;
  TH1D h_total_pt;
  std::map<std::string, WorkingPointHistograms> workingPointHistograms;

  // Lepton and Z distributions
  std::map<std::string, LeptonHistograms> leptonHistograms;
  std::map<std::string, ZHistograms> zHistograms;

  // Jet distributions by radius
  std::map<int, JetCollectionHistograms> jetHistograms;
};

}  // namespace zll

void analyze_HI_TTreeReader_Zll(const char* collision_type = "PbPb23",
                                const char* sample_name = "data",
                                std::string lepton = "muon",
                                std::string input_file_list = "samples_root_files.txt",
                                bool corrected_electrons = false,
                                const char* eventWeightFile = "",
                                bool applyTrigger = true,
                                bool centralityOnly = false,
                                 bool studyJetMatching = false,
                                const char* eventWeightFileCen0_30 = "",
                                const char* eventWeightFileCen30_80 = "") {
  using namespace zll;
  using Clock = std::chrono::steady_clock;
  const auto analysisStart = Clock::now();
  const auto reportTiming = [](const char* stage, Clock::time_point start, Clock::time_point end) {
    std::cout << "[Timing] " << stage << ": "
              << std::chrono::duration<double>(end - start).count() << " s" << std::endl;
  };
  TH1::SetDefaultSumw2(true);
                   
  // ============================================================
  // 1. Analysis configuration
  // ============================================================
  
  // Centrality selections
  const std::map<std::string, std::pair<int, int>> centralityStages = {
      {"Cen0_100",  { 0, 100}},
      {"Cen0_30",   { 0,  30}},
      {"Cen30_80",  {30,  80}},
      {"Cen80_100", {80, 100}}
  };

  // PbPb event-quality selection (Data and MC), before any lepton cuts.
  constexpr auto vertexZMax = 15.0;
  const std::vector<std::string> eventFilterNames = {
      "pprimaryVertexFilter", "pclusterCompatibilityFilter", "pphfCoincFilter2Th4"};

  // Preliminary lepton selection
  constexpr auto leptonPtMin = 20.0;
  constexpr auto muonEtaMax = 2.4;
  // Id and isolation Requirements
  constexpr auto muonIdName = "TightID";
  constexpr auto muonIsolationName = "MVAIsoWP95";
  constexpr auto electronIdName =  "MVAIdWP95";
  constexpr auto electronIsolationName = "MVAIsoWP95";

  // Z candidate selection: nominal thresholds from the Trieste dimuon analysis.
  constexpr auto zMassMin = 60.0;
  constexpr auto zMassMax = 120.0;
  constexpr auto zPtMin = 40.0;
  constexpr auto zPtMax = 9999.0;

  // Active lepton and dilepton diagnostic stages.
  const std::vector<std::string> leptonStages = {
      "Inclusive", "Kinematic", "ID", "Isolation", "PairSelection"
  };
  const std::vector<std::string> zStages = {
      "Inclusive", "LeptonSelection", "MassSelection", "PtSelection", "JetSelection"
  };

  // Lepton masses [GeV]
  constexpr auto muonMass = 0.1056583755;
  constexpr auto electronMass = 0.00051099895;

  // Jet collections (R x 10)
  const std::vector<int> jetRadii = {2, 3, 4};

  // Jet selection
  constexpr auto jetPtMin = 30.0;
  constexpr auto jetEtaMax = 2.1;
  constexpr auto leptonJetDeltaRMin = 0.2;
  constexpr auto genMatchPtMin = 10.0;
  constexpr auto genMatchEtaMax = 3.0;
  constexpr auto genMatchDeltaRMax = 0.1;
  const auto recoilDeltaPhiMin = 7.0 * TMath::Pi() / 8.0;

  // Cumulative jet selection stages and ranked jet categories
  const std::vector<std::string> jetStages = {
      "Inclusive", "Kinematic", "LeptonCleaning", "Leading",
      "Recoil", "LeadingRecoil", "SubLeadingRecoil"
  };

  // ============================================================
  // 2. Channel and sample configuration
  // ============================================================

  // Specialize for the chosen lepton
  const auto isMuon = lepton == "muon";
  const auto isElectron = lepton == "electron";

  if (!isMuon && !isElectron) {
    std::cerr << "Invalid lepton channel: " << lepton << std::endl;
    return;
  }
  const auto leptonMass = isMuon ? muonMass : electronMass;

  // Keep the existing preliminary lepton requirements for both diagnostics
  // and the selected opposite-sign pair.
  const auto passLeptonKinematics = [&](const TLorentzVector& p4) {
    if (p4.Pt() <= leptonPtMin)
      return false;
    if (isMuon && std::abs(p4.Eta()) >= muonEtaMax)
      return false;
    return true;
  };

  const std::string idName = isMuon ? muonIdName : electronIdName;
  const std::string isolationName = isMuon ? muonIsolationName : electronIsolationName;
  const std::string idBranch = isMuon ? "recoIDTight" : "ele" + idName;
  const std::string isolationBranch = (isMuon ? "reco" : "ele") + isolationName;

  const auto passLeptonId = [&](const std::map<std::string, WorkingPoint>& wp, int i) {
    const auto& id = wp.at(idName);
    return isMuon ? (*id.muon)[i] : (*id.electron)[i] > 0;
  };

  const auto passLeptonIsolation = [&](const std::map<std::string, WorkingPoint>& wp, int i) {
    const auto& iso = wp.at(isolationName);
    return isMuon ? (*iso.muon)[i] : (*iso.electron)[i] > 0;
  };

  const TString collision_name = collision_type;
  const TString file_name = sample_name;
  const auto isData = file_name.Contains("data");
  const auto isPbPb = collision_name.Contains("PbPb");
  const auto needsHiTree = isPbPb || !isData;
  if (studyJetMatching && (isData || !isPbPb))
    throw std::runtime_error("Jet matching diagnostic is supported only for PbPb MC");
  // Nominal PbPb 2023 single-lepton triggers, common to data and MC.
  // Keep the no-trigger baseline available for validation; other collision
  // configurations retain their previous behavior until their menu is defined.
  const bool requireTrigger = applyTrigger && collision_name == "PbPb23";
  const std::string triggerPath = !requireTrigger ? "" :
      isMuon ? "HLT_HIL2SingleMu7_v3" : "HLT_HIEle20Gsf_v10";
  if (requireTrigger)
    std::cout << "Requiring " << (isData ? "data" : "MC") << " trigger: " << triggerPath << std::endl;
  else if (applyTrigger)
    std::cout << "No nominal trigger configured for " << collision_type << std::endl;

  // Event environment corrections are optional and only defined for PbPb MC.
  std::unique_ptr<EventWeights> eventWeights, weightsCen0_30, weightsCen30_80;
  const bool hasGlobalWeights = eventWeightFile && *eventWeightFile;
  const bool hasCen0_30Weights = eventWeightFileCen0_30 && *eventWeightFileCen0_30;
  const bool hasCen30_80Weights = eventWeightFileCen30_80 && *eventWeightFileCen30_80;
  const bool useCentralityDependentWeights = hasCen0_30Weights || hasCen30_80Weights;
  if (useCentralityDependentWeights &&
      (!hasCen0_30Weights || !hasCen30_80Weights || hasGlobalWeights || centralityOnly))
    throw std::runtime_error("Centrality-dependent rho/vz corrections require both class files "
                             "and cannot be combined with global or centrality-only weights");
  if (centralityOnly && !hasGlobalWeights)
    throw std::runtime_error("Centrality-only correction requires a weight file");
  if ((hasGlobalWeights || useCentralityDependentWeights) && (isData || !isPbPb))
    throw std::runtime_error("Event reweighting is supported only for PbPb MC");

  const auto loadEventWeights = [&](const char* fileName, const char* expectedCentrality) {
    auto weights = std::make_unique<EventWeights>(
        fileName, collision_type, lepton, isElectron && corrected_electrons,
        centralityOnly, expectedCentrality);
    if (weights->sourceMCTriggerPath() != triggerPath)
      throw std::runtime_error("Event weights must be derived with the same MC trigger selection");
    std::cout << "Using " << weights->description() << " from " << fileName
              << "\nDerived at " << weights->sourceHistogram() << std::endl;
    return weights;
  };
  if (useCentralityDependentWeights) {
    weightsCen0_30 = loadEventWeights(eventWeightFileCen0_30, "Cen0_30");
    weightsCen30_80 = loadEventWeights(eventWeightFileCen30_80, "Cen30_80");
    // The two weights must describe the same input samples and Z selection.
    const auto& hist0 = weightsCen0_30->sourceHistogram();
    const auto& hist1 = weightsCen30_80->sourceHistogram();
    if (weightsCen0_30->sourceDataFile() != weightsCen30_80->sourceDataFile() ||
        weightsCen0_30->sourceMCFile() != weightsCen30_80->sourceMCFile() ||
        hist0.substr(hist0.find('/')) != hist1.substr(hist1.find('/')))
      throw std::runtime_error("Centrality-dependent weights must use the same source samples and selection");
    if (weightsCen0_30->rhoNormalization() != weightsCen30_80->rhoNormalization())
      throw std::runtime_error("Centrality-dependent weights must use the same rho normalization");
    std::cout << "Centrality-dependent rho/vz corrections: 0-30%, 30-80%; "
              << "unity correction in 80-100%\n"
              << "Rho normalization: " << weightsCen0_30->rhoNormalization() << std::endl;
  } else if (hasGlobalWeights) {
    eventWeights = loadEventWeights(eventWeightFile, "Cen0_100");
  }

  const bool useInclusiveRhoNormalization = useCentralityDependentWeights &&
      weightsCen0_30->rhoNormalization() == "inclusive";

  // Use a placeholder centrality for the pp case
  const auto activeCentralityStages = isPbPb ? centralityStages
    : std::map<std::string, std::pair<int, int>>{{"Inclusive", {0, 100}}}; 

  // ============================================================
  // 3. Input files and tree initialization
  // ============================================================

  // Initialize the lepton chain and optional friend chains.
  std::map<int, std::string> inclusiveJetPaths;
  std::map<int, std::unique_ptr<TChain>> inclusiveJetTrees;
  TChain hiFJRhoAnalyzerFinerBins("hiFJRhoAnalyzerFinerBins");
  TChain HiTree("hiEvtAnalyzer/HiTree");
  TChain skimanalysis("skimanalysis/HltTree");
  TChain hltanalysis("hltanalysis/HltTree");
  TChain data("data");
  std::vector<std::string> matched_files;

  // Process all files explicitly provided in the input list.
  std::ifstream infile(input_file_list);
  if (!infile.is_open()) {
      std::cerr << "\n[ERROR] Cannot open " << input_file_list << "! Run list_samples.py first." << std::endl;
      return;
  }
  std::string line;
  while (std::getline(infile, line)) {
    if (!line.empty())
      matched_files.push_back(line);
  }
  infile.close();

  std::cout << "Found " << matched_files.size() << " input files" << std::endl;
  if (matched_files.empty())
    throw std::runtime_error("No input files in " + input_file_list);
  std::cout << "[0] " << matched_files.front() << std::endl;
  if (matched_files.size() > 1)
    std::cout << "... and " << matched_files.size() - 1 << " more files." << std::endl;

  const char* leptonTree = isMuon ? "/muonAnalyzer/MuonTree" 
    : corrected_electrons ? "/ggHiNtuplizerCorrected/EventTree" : "/ggHiNtuplizer/EventTree";

  // ------------------------------------------------------------
  // Input validation and jet collection discovery
  // ------------------------------------------------------------
  // Discover the available R = 0.2, 0.3 and 0.4 jet collections.
  // Validate entry counts per file, since friend chains use entry alignment.
  // Accept a consistent subset of radii, including older lepton-only forests.
  const auto validationStart = Clock::now();
  auto firstFile = true;
  std::vector<std::pair<std::string, Long64_t>> validatedFiles;
  Long64_t nEmptyFiles = 0;
  Long64_t nFilesWithoutDataTrigger = 0;
  Long64_t nEntriesWithoutDataTrigger = 0;
  for (const auto& path : matched_files) {
    TDirectory::TContext context;
    std::unique_ptr<TFile> file(TFile::Open(path.c_str(), "READ"));
    if (!file || file->IsZombie() || file->TestBit(TFile::kRecovered))
      throw std::runtime_error("Cannot open intact input file: " + path);

    auto* leptons = file->Get<TTree>(leptonTree + 1);
    if (!leptons)
      throw std::runtime_error("Missing lepton tree in " + path);

    // Empty forests can legitimately lack branches booked on the first event.
    // Exclude them before schema discovery and before populating friend chains.
    if (leptons->GetEntries() == 0) {
      // Do not mistake a nonempty but misaligned event tree for an empty forest.
      for (const char* treePath : {"hiEvtAnalyzer/HiTree", "hltanalysis/HltTree",
                                  "skimanalysis/HltTree", "hiFJRhoAnalyzerFinerBins/t"}) {
        auto* tree = file->Get<TTree>(treePath);
        if (tree && tree->GetEntries() != 0)
          throw std::runtime_error("Nonempty " + std::string(treePath) +
                                   " in empty lepton forest: " + path);
      }
      ++nEmptyFiles;
      std::cout << "Skipping empty forest: " << path << std::endl;
      continue;
    }

    if (isPbPb) {
      auto* rhoTree = file->Get<TTree>("hiFJRhoAnalyzerFinerBins/t");

      if (!rhoTree || leptons->GetEntries() != rhoTree->GetEntries())
        throw std::runtime_error("Missing or misaligned rho tree in " + path);

      auto* skimTree = file->Get<TTree>("skimanalysis/HltTree");
      if (!skimTree || leptons->GetEntries() != skimTree->GetEntries())
        throw std::runtime_error("Missing or misaligned skim tree in " + path);
      for (const auto& filter : eventFilterNames)
        if (!skimTree->GetBranch(filter.c_str()))
          throw std::runtime_error("Missing event filter " + filter + " in " + path);
    }
    
    if (needsHiTree){
      auto* hiTree = file->Get<TTree>("hiEvtAnalyzer/HiTree");

      if (!hiTree || leptons->GetEntries() != hiTree->GetEntries())
        throw std::runtime_error("Missing or misaligned hi tree in " + path);
      if (!isData && !hiTree->GetBranch("weight"))
        throw std::runtime_error("Missing generator weight in " + path);
      if (isPbPb && !hiTree->GetBranch("vz"))
        throw std::runtime_error("Missing primary vertex z in " + path);
    }

    if (requireTrigger) {
      auto* hltTree = file->Get<TTree>("hltanalysis/HltTree");
      if (!hltTree || hltTree->GetEntries() != leptons->GetEntries())
        throw std::runtime_error("Missing or misaligned HLT tree in " + path);
      if (!hltTree->GetBranch(triggerPath.c_str())) {
        // TriggerAnalyzer books branches from the first event's menu.
        // Old electron data menus may contain only v8/v9. Exclude such
        // files explicitly, never silently accept an absent trigger bit.
        const bool olderElectronMenu = isData && isElectron &&
            triggerPath == "HLT_HIEle20Gsf_v10" &&
            (hltTree->GetBranch("HLT_HIEle20Gsf_v8") ||
             hltTree->GetBranch("HLT_HIEle20Gsf_v9"));
        if (!olderElectronMenu)
          throw std::runtime_error("Missing required trigger " + triggerPath + " in " + path);
        ++nFilesWithoutDataTrigger;
        nEntriesWithoutDataTrigger += leptons->GetEntries();
        std::cout << "Skipping data file with older HLT menu: " << path << std::endl;
        continue;
      }
    }

    // ID and isolation are mandatory for the selected pair, in both data and MC.
    for (const auto& branch : {idBranch, isolationBranch}) {
      if (!leptons->GetBranch(branch.c_str()))
        throw std::runtime_error("Missing required lepton working point " + branch + " in " + path);
    }

    std::map<int, std::string> available;
    for (auto r : jetRadii) {
      std::string treePath = Form(isPbPb ? "akCs%dPFJetAnalyzer/t" : "ak%dPFJetAnalyzer/t", r);
      auto* tree = file->Get<TTree>(treePath.c_str());
      // pp ak0 denotes original MiniAOD R=0.4 jets, not radius zero.
      // Prefer the explicit ak4 collection when both are available.
      if (!tree && !isPbPb && r == 4) {
        treePath = "ak0PFJetAnalyzer/t";
        tree = file->Get<TTree>(treePath.c_str());
      }
      if (!tree)
        continue;
      available.emplace(r, treePath);
      if (tree->GetEntries() != leptons->GetEntries())
        throw std::runtime_error("Jet/lepton entry count mismatch for " + treePath + " in " + path);
      
      for (const char* branch : {"nref", "rawpt", "jtpt", "jteta", "jtphi"}) {
        if (!tree->GetBranch(branch))
          throw std::runtime_error(
              "Missing branch " + std::string(branch) +
              " for " + treePath + " in " + path);
      }
      if (studyJetMatching) {
        for (const char* branch : {"ngen", "genpt", "geneta", "genphi"})
          if (!tree->GetBranch(branch))
            throw std::runtime_error("Missing generator jet branch " + std::string(branch) +
                                     " for " + treePath + " in " + path);
      }
    }

    if (!firstFile && available != inclusiveJetPaths)
      throw std::runtime_error("Mixed jet schemas in inclusive sample: " + path);
    inclusiveJetPaths = available;
    firstFile = false;
    validatedFiles.emplace_back(path, leptons->GetEntries());
  }

  if (nEmptyFiles)
    std::cout << "Excluded empty forests: " << nEmptyFiles << std::endl;
  if (validatedFiles.empty())
    throw std::runtime_error("No nonempty input files with the requested schema");
  if (nFilesWithoutDataTrigger)
    std::cout << "Excluded older-menu data files: " << nFilesWithoutDataTrigger
              << "; entries: " << nEntriesWithoutDataTrigger << std::endl;
  const auto validationEnd = Clock::now();
  reportTiming("Input validation", validationStart, validationEnd);

  const auto chainStart = Clock::now();

  for (const auto& [r, treePath] : inclusiveJetPaths) {
    inclusiveJetTrees[r] = std::make_unique<TChain>(Form("jetTreeR0%d", r));
    std::cout << "Inclusive R = " << r / 10. << " jets: " << treePath << std::endl;
  }
  if (studyJetMatching && inclusiveJetTrees.empty())
    throw std::runtime_error("No jet collections for the jet matching diagnostic");
  if (inclusiveJetTrees.empty())
    std::cout << "No jet trees available: running lepton-only inclusive analysis" << std::endl;

  // ------------------------------------------------------------
  // Chain population and friend-tree alignment
  // ------------------------------------------------------------
  // Add the same ordered list of files to each chain, reusing the entry
  // counts checked above to avoid reopening files just to count entries.
  for (const auto& [path, nEntries] : validatedFiles) {
    data.Add(TString(path + leptonTree), nEntries);
    
    if (isPbPb) {
      hiFJRhoAnalyzerFinerBins.Add(TString(path) + "/hiFJRhoAnalyzerFinerBins/t", nEntries);
      skimanalysis.Add(TString(path) + "/skimanalysis/HltTree", nEntries);
    }
    
    if (needsHiTree)
      HiTree.Add(TString(path) + "/hiEvtAnalyzer/HiTree", nEntries);

    if (requireTrigger)
      hltanalysis.Add(TString(path) + "/hltanalysis/HltTree", nEntries);

    for (auto& [r, tree] : inclusiveJetTrees)
      tree->Add(TString(path + "/" + inclusiveJetPaths.at(r)), nEntries);
  }

  if (isPbPb) {
    data.AddFriend(&hiFJRhoAnalyzerFinerBins);
    data.AddFriend(&skimanalysis, "skimanalysis");
  }
  
  if (needsHiTree)
    data.AddFriend(&HiTree, "HiTree");

  if (requireTrigger)
    data.AddFriend(&hltanalysis, "hltanalysis");

  // Matching mode positions each radius reader explicitly by global entry.
  // Do not attach the same chains as friends in that mode.
  if (!studyJetMatching)
    for (auto& [r, tree] : inclusiveJetTrees)
      data.AddFriend(tree.get(), Form("jetTreeR0%d", r));

  // Calculate Total Events BEFORE initializing the Reader
  Long64_t total_events = data.GetEntries();

  if (isPbPb && hiFJRhoAnalyzerFinerBins.GetEntries() != total_events)
    throw std::runtime_error("Inclusive lepton/rho chain entry count mismatch");
  if (isPbPb && skimanalysis.GetEntries() != total_events)
    throw std::runtime_error("Inclusive lepton/skim chain entry count mismatch");
  if (needsHiTree && HiTree.GetEntries() != total_events)
    throw std::runtime_error("Inclusive lepton/hi chain entry count mismatch");
  if (requireTrigger && hltanalysis.GetEntries() != total_events)
    throw std::runtime_error("Inclusive lepton/HLT chain entry count mismatch");
  
  for (auto& [r, tree] : inclusiveJetTrees) {
    if (tree->GetEntries() != total_events)
      throw std::runtime_error("Inclusive jet/lepton chain entry count mismatch for R0" + std::to_string(r));
  }

  // Inspect the first tree for WP branches before creating the reader.
  if (total_events > 0 && (data.LoadTree(0) < 0 || !data.GetTree()))
    throw std::runtime_error("Cannot load the first lepton tree");

  const auto chainEnd = Clock::now();
  reportTiming("Chain initialization", chainStart, chainEnd);

  // ============================================================
  // 4. Branch readers and event-level helpers
  // ============================================================

  // Initialize Reader AFTER touching the Chain
  TTreeReader fReader(&data);

  // Reconstructed leptons branches
  TTreeReaderValue<Int_t> nReco = {fReader, isMuon ? "nReco" : "nEle"};
  TTreeReaderArray<Float_t> recoPt = {fReader, isMuon ? "recoPt" : "elePt"};
  TTreeReaderArray<Float_t> recoEta = {fReader, isMuon ? "recoEta" : "eleEta"};
  TTreeReaderArray<Float_t> recoPhi = {fReader, isMuon ? "recoPhi" : "elePhi"};
  TTreeReaderArray<Int_t> recoCharge = {fReader, isMuon ? "recoCharge" : "eleCharge"};
  
  auto computeAvgRho = [](TTreeReaderArray<double>* rho) {
    double sum_rho = 0;

    if (!rho || rho->GetSize() == 0)
      return 0.0;

    for (auto i = 0u; i < rho->GetSize(); ++i) {
      if ((*rho)[i] > 0)
        sum_rho += (*rho)[i];
    }

    return sum_rho / rho->GetSize();
  };
  // ------------------------------------------------------------
  // PbPb event readers
  // ------------------------------------------------------------
  std::unique_ptr<TTreeReaderArray<double>> rho;
  std::unique_ptr<TTreeReaderValue<Int_t>> centrality_bin;
  std::unique_ptr<TTreeReaderValue<Float_t>> vertexZ;
  std::vector<std::unique_ptr<TTreeReaderValue<Int_t>>> eventFilterReaders;
  if (isPbPb){
    rho = std::make_unique<TTreeReaderArray<double>>(fReader, "hiFJRhoAnalyzerFinerBins.rho");
    centrality_bin = std::make_unique<TTreeReaderValue<Int_t>>(fReader, "HiTree.hiBin");
    vertexZ = std::make_unique<TTreeReaderValue<Float_t>>(fReader, "HiTree.vz");
    for (const auto& filter : eventFilterNames)
      eventFilterReaders.emplace_back(std::make_unique<TTreeReaderValue<Int_t>>(
          fReader, ("skimanalysis." + filter).c_str()));
  }

  // ------------------------------------------------------------
  // Optional trigger decision (data and MC)
  // ------------------------------------------------------------
  std::unique_ptr<TTreeReaderValue<Int_t>> triggerReader;
  if (requireTrigger)
    triggerReader = std::make_unique<TTreeReaderValue<Int_t>>(
        fReader, ("hltanalysis." + triggerPath).c_str());

  // ------------------------------------------------------------
  // Generator event weight (MC only)
  // ------------------------------------------------------------
  std::unique_ptr<TTreeReaderValue<Float_t>> genWeightReader;

  if (!isData)
    genWeightReader = std::make_unique<TTreeReaderValue<Float_t>>(fReader, "HiTree.weight");

  // ------------------------------------------------------------
  // Lepton working-point readers
  // ------------------------------------------------------------
  std::map<std::string, WorkingPoint> workingPoints;

  // Data needs only the nominal selection readers. MC also retains the
  // optional working-point diagnostics from the original analysis.
  auto initWPReader = [&](const std::string& name, const std::string& branch) {
    if (isData && name != idName && name != isolationName)
      return;
    if (!data.GetTree()->GetBranch(branch.c_str())) {
      if (name == idName || name == isolationName)
        throw std::runtime_error("Missing required lepton working point: " + branch);
      std::cout << "Skipping unavailable WP: " << branch << std::endl;
      return;
    }

    auto& wp = workingPoints[name];
    if (isMuon)
      wp.muon = std::make_unique<TTreeReaderArray<bool>>(fReader, branch.c_str());
    else
      wp.electron = std::make_unique<TTreeReaderArray<int>>(fReader, branch.c_str());
  };

  if (total_events > 0) {
    if (isMuon) {
      initWPReader("TightID", "recoIDTight");

      for (auto wp : {80, 85, 90, 95}) {
        const std::string label = "MVAIsoWP" + std::to_string(wp);
        initWPReader(label, "reco" + label);
      }
    } else {
      for (auto wp : {80, 85, 90, 95}) {
        const std::string id = "MVAIdWP" + std::to_string(wp);
        const std::string iso = "MVAIsoWP" + std::to_string(wp);
        initWPReader(id, "ele" + id);
        initWPReader(iso, "ele" + iso);
      }

      for (auto wp : {70, 80, 90, 95}) {
        const std::string label = "CutIdWP" + std::to_string(wp);
        initWPReader(label, "ele" + label);
      }
    }
  }

  if (total_events > 0 &&
      (workingPoints.count(idName) == 0 || workingPoints.count(isolationName) == 0))
    throw std::runtime_error("Cannot initialize required lepton working-point readers");

  // ------------------------------------------------------------
  // Jet readers by radius
  // ------------------------------------------------------------
  std::map<int, JetCollection> jets;

  for (const auto& [r, tree] : inclusiveJetTrees) {
    auto& jet = jets[r];
    // Keep the existing friend-reader path for ordinary analysis. In the
    // matching study read both reco and gen arrays from their own radius
    // chain, where the leaf counters nref and ngen are unambiguous.
    if (studyJetMatching)
      jet.reader = std::make_unique<TTreeReader>(tree.get());
    auto& reader = jet.reader ? *jet.reader : fReader;
    const std::string prefix = jet.reader ? "" : "jetTreeR0" + std::to_string(r) + ".";

    jet.nref = std::make_unique<TTreeReaderValue<Int_t>>(reader, (prefix + "nref").c_str());
    jet.rawpt = std::make_unique<TTreeReaderArray<Float_t>>(reader, (prefix + "rawpt").c_str());
    jet.pt = std::make_unique<TTreeReaderArray<Float_t>>(reader, (prefix + "jtpt").c_str());
    jet.eta = std::make_unique<TTreeReaderArray<Float_t>>(reader, (prefix + "jteta").c_str());
    jet.phi = std::make_unique<TTreeReaderArray<Float_t>>(reader, (prefix + "jtphi").c_str());
    if (studyJetMatching) {
      jet.ngen = std::make_unique<TTreeReaderValue<Int_t>>(reader, "ngen");
      jet.genpt = std::make_unique<TTreeReaderArray<Float_t>>(reader, "genpt");
      jet.geneta = std::make_unique<TTreeReaderArray<Float_t>>(reader, "geneta");
      jet.genphi = std::make_unique<TTreeReaderArray<Float_t>>(reader, "genphi");
    }

  }

  // ============================================================
  // 5. Histogram initialization
  // ============================================================

  const std::string lepton_label = isMuon ? "mumu" : "ee";
  const std::string lepton_name = isMuon ? "#mu" : "e";
  const std::string pair_label = lepton_name + lepton_name;

  // Map of CentralityHistograms for each CentralityStage
  std::map<std::string, CentralityHistograms> centralityHistograms;

  for (const auto& [cenStage, range] : activeCentralityStages) {
    auto& hist = centralityHistograms[cenStage];
    // ------------------------------------------------------------
    // Event-level distributions
    // ------------------------------------------------------------
    hist.h_avg_rho.SetDirectory(nullptr);
    hist.h_avg_rho.SetName("h_avg_rho");
    hist.h_avg_rho.SetTitle(";<#rho> [GeV];Events");
    hist.h_avg_rho.SetBins(50, 0, 400);

    hist.h_centrality.SetDirectory(nullptr);
    hist.h_centrality.SetName("h_centrality");
    hist.h_centrality.SetTitle(";Centrality [%];Events");
    hist.h_centrality.SetBins(200, 0, 100);

    // ------------------------------------------------------------
    // Lepton working-point diagnostics (MC)
    // ------------------------------------------------------------
    hist.h_total_eta.SetDirectory(nullptr);
    hist.h_total_eta.SetName(("h_total_eta_" + lepton_label).c_str());
    hist.h_total_eta.SetTitle((";#eta^{" + lepton_name + "};Leptons").c_str());
    hist.h_total_eta.SetBins(50, -2.5, 2.5);

    hist.h_total_pt.SetDirectory(nullptr);
    hist.h_total_pt.SetName(("h_total_pt_" + lepton_label).c_str());
    hist.h_total_pt.SetTitle((";p_{T}^{" + lepton_name + "} [GeV];Leptons").c_str());
    hist.h_total_pt.SetBins(50, 0, 100);

    for (auto& [name, wp] : workingPoints) {
      auto& wpHist =  hist.workingPointHistograms[name];

      wpHist.h_pass_eta.SetDirectory(nullptr);
      wpHist.h_pass_eta.SetName(("h_pass_" + name + "_eta_" + lepton_label).c_str());
      wpHist.h_pass_eta.SetTitle((";#eta^{" + lepton_name + "};Passing leptons").c_str());
      wpHist.h_pass_eta.SetBins(50, -2.5, 2.5);

      wpHist.h_pass_pt.SetDirectory(nullptr);
      wpHist.h_pass_pt.SetName(("h_pass_" + name + "_pt_" + lepton_label).c_str());
      wpHist.h_pass_pt.SetTitle((";p_{T}^{" + lepton_name + "} [GeV];Passing leptons").c_str());
      wpHist.h_pass_pt.SetBins(50, 0, 100);
    }

    // ------------------------------------------------------------
    // Book lepton-Z-jets histograms
    // ------------------------------------------------------------
    
    // Lepton distributions
    for (const auto& stage : leptonStages)
      hist.leptonHistograms[stage].book(lepton_label, lepton_name);

    // Z distributions
    for (const auto& stage : zStages)
      hist.zHistograms[stage].book(pair_label, isPbPb);

    // Jet distributions
    for (const auto& [r, jet] : jets) {
      auto& jetHist = hist.jetHistograms[r];

      for (const auto& stage : jetStages)
        jetHist.histograms[stage].book(r);

      jetHist.zAfterRecoil.book(pair_label, isPbPb);
      // The inclusive TH3 already contains centrality: avoid duplicate booking/filling.
      if (studyJetMatching && cenStage == "Cen0_100") {
        jetHist.matching = std::make_unique<JetMatchingHistograms>();
        jetHist.matching->book();
      }
    }
  }

  // ============================================================
  // 6. Event loop
  // ============================================================

  NormalizationInfo normalization;
  normalization.book();
  Long64_t nTriggerPassed = 0;
  double sumTriggerPassedGenWeights = 0.0;
  
  // Inspect the existing caches at the end of each input file, without
  // creating a cache or forcing a tree/file to load.
  struct CacheProfile {
    TChain* chain;
    Long64_t samples = 0;
    Long64_t withCache = 0;
    Int_t minBuffer = 0;
    Int_t maxBuffer = 0;

    void sample() {
      ++samples;
      auto* tree = chain->GetTree();
      auto* file = tree ? tree->GetCurrentFile() : nullptr;
      const auto* cache = file ? tree->GetReadCache(file, false) : nullptr;
      if (!cache)
        return;
      const auto size = cache->GetBufferSize();
      minBuffer = withCache == 0 ? size : std::min(minBuffer, size);
      maxBuffer = std::max(maxBuffer, size);
      ++withCache;
    }
  };

  std::map<std::string, CacheProfile> cacheProfiles;
  cacheProfiles.emplace("leptons", CacheProfile{&data});
  if (isPbPb) {
    cacheProfiles.emplace("rho", CacheProfile{&hiFJRhoAnalyzerFinerBins});
    cacheProfiles.emplace("skim", CacheProfile{&skimanalysis});
  }
  if (needsHiTree)
    cacheProfiles.emplace("HiTree", CacheProfile{&HiTree});
  if (requireTrigger)
    cacheProfiles.emplace("HLT", CacheProfile{&hltanalysis});
  for (const auto& [r, tree] : inclusiveJetTrees)
    cacheProfiles.emplace("jetTreeR0" + std::to_string(r), CacheProfile{tree.get()});

  // Validated file boundaries are known in advance. Sampling before Next()
  // at a boundary also handles events rejected by an early continue.
  size_t profileFileIndex = 0;
  Long64_t profileFileEnd = validatedFiles.front().second;
  Long64_t nextCalls = 0;
  Long64_t fileStarts = 0;
  Int_t previousTreeNumber = -1;
  double nextWall = 0.0;
  double fileStartNextWall = 0.0;
  double maxFileStartNextWall = 0.0;

  reportTiming("Reader and histogram setup", chainEnd, Clock::now());
  const auto bytesReadStart = TFile::GetFileBytesRead();
  const auto readCallsStart = TFile::GetFileReadCalls();
  const auto cpuStart = std::clock();
  const auto eventLoopStart = Clock::now();

  while (true) {
    if (profileFileIndex < validatedFiles.size() &&
        normalization.nEvents == profileFileEnd) {
      for (auto& [name, profile] : cacheProfiles)
        profile.sample();
      ++profileFileIndex;
      if (profileFileIndex < validatedFiles.size())
        profileFileEnd += validatedFiles[profileFileIndex].second;
    }

    const auto nextStart = Clock::now();
    const bool hasEntry = fReader.Next();
    const auto nextSeconds = std::chrono::duration<double>(Clock::now() - nextStart).count();
    ++nextCalls;
    nextWall += nextSeconds;
    if (!hasEntry)
      break;

    // This is the time of Next() on the first event of each physical
    // input file, including the first file. It is not a pure open timer:
    // it includes reader/proxy setup and synchronization of friend trees.
    const auto treeNumber = data.GetTreeNumber();
    if (treeNumber != previousTreeNumber) {
      ++fileStarts;
      fileStartNextWall += nextSeconds;
      maxFileStartNextWall = std::max(maxFileStartNextWall, nextSeconds);
      previousTreeNumber = treeNumber;
    }

    // retrieve the normalization info
    const auto genWeight = isData ? 1.0 : **genWeightReader;
    normalization.fill(genWeight);

    // Keep the inclusive generator normalization before the trigger cut.
    if (requireTrigger) {
      const auto decision = **triggerReader;
      // In data an unavailable version (-1) is not a passing decision.
      // MC must have a valid simulated decision for every input event.
      if (isData && decision == -1)
        continue;
      if (decision != 0 && decision != 1)
        throw std::runtime_error("Invalid or unavailable trigger decision: " + triggerPath);
      if (decision == 0)
        continue;
      ++nTriggerPassed;
      sumTriggerPassedGenWeights += genWeight;
    }

    // Apply the same PbPb event-quality requirements to Data and MC.
    // Keep normalization above these cuts: the denominator includes every
    // input event, including those rejected by the event-quality selection.
    if (isPbPb) {
      bool passEventFilters = true;
      for (const auto& filter : eventFilterReaders) {
        if (**filter <= 0) {
          passEventFilters = false;
          break;
        }
      }
      if (!passEventFilters)
        continue;
      const auto vz = **vertexZ;
      if (!std::isfinite(vz) || std::abs(vz) > vertexZMax)
        continue;
    }

    // retrieve the centrality bin (set to 0 if pp)
    const auto hiBin = isPbPb ? **centrality_bin : 0;

    if (isPbPb && (hiBin < 0 || hiBin >= 200)) {
      std::cerr << "WARNING: Invalid hiBin = " << hiBin
                << " at event " << normalization.nEvents << std::endl;
      continue;
    }

    // Apply the same event correction once, before filling any physics
    // histogram or centrality interval. Keep the generator denominator above
    // all selections and corrections. With no weight file, retain lazy rho
    // evaluation after OS pairing, as in the original analysis.
    // Choose a single prescription from disjoint hiBin intervals, not from
    // the (overlapping) histogram categories. In 80-100% use generator weight only.
    const EventWeights* weights = useCentralityDependentWeights
        ? (hiBin < 60 ? weightsCen0_30.get() : hiBin < 160 ? weightsCen30_80.get() : nullptr)
        : eventWeights.get();
    const bool usesRhoWeights = weights && weights->usesRho();
    const auto weightedAvgRho = usesRhoWeights ? computeAvgRho(rho.get()) : 0.0;
    const auto eventWeight = weights
        ? genWeight * weights->weight(weightedAvgRho, **vertexZ, hiBin / 2.0)
        : genWeight;
    if (!std::isfinite(eventWeight))
      throw std::runtime_error("Non-finite event weight");

    // Check WP array alignment before indexing, for data as well as MC.
    if (*nReco < 0)
      throw std::runtime_error("Negative reconstructed lepton multiplicity");
    for (const auto& [name, wp] : workingPoints) {
      const auto size = isMuon ? wp.muon->GetSize() : wp.electron->GetSize();
      if (size != static_cast<size_t>(*nReco))
        throw std::runtime_error("Inconsistent lepton multiplicity for " + name);
    }

    for (const auto& [cenStage, range] : activeCentralityStages) {
      const auto& [min, max] = range;

      // Fill every centrality interval containing this event.
      if (isPbPb && (hiBin < 2 * min || hiBin >= 2 * max))
        continue;

      auto& hist = centralityHistograms.at(cenStage);

      // ------------------------------------------------------------
      // Lepton working-point diagnostics (MC)
      // ------------------------------------------------------------
      // WP passing fractions conditional on reconstruction, before pair selection.
      if (!isData) {
        for (int i = 0; i < *nReco; ++i) {
          hist.h_total_eta.Fill(recoEta[i], eventWeight);
          hist.h_total_pt.Fill(recoPt[i], eventWeight);

          for (auto& [name, wp] : workingPoints) {
            // Electron flags are integers: only positive values pass.
            const auto passWP = isMuon ? (*wp.muon)[i] : (*wp.electron)[i] > 0;
            if (passWP) {
              auto& wpHist = hist.workingPointHistograms.at(name);
              wpHist.h_pass_eta.Fill(recoEta[i], eventWeight);
              wpHist.h_pass_pt.Fill(recoPt[i], eventWeight);
            }
          }
        }
      }

      // -----------------------------------------------------------------
      // Cumulative single-lepton selections and opposite-sign pairing
      // -----------------------------------------------------------------
      auto& inclusiveLeptons = hist.leptonHistograms.at("Inclusive");
      auto& kinematicLeptons = hist.leptonHistograms.at("Kinematic");
      auto& idLeptons = hist.leptonHistograms.at("ID");
      auto& isolationLeptons = hist.leptonHistograms.at("Isolation");

      int iInclusiveMinus = -1, iInclusivePlus = -1;
      int iSelectedMinus = -1, iSelectedPlus = -1;
      const auto updatePair = [&](int i, int& minus, int& plus) {
        if (recoCharge[i] == -1) {
          if (minus == -1 || recoPt[i] > recoPt[minus])
            minus = i;
        } else if (recoCharge[i] == +1) {
          if (plus == -1 || recoPt[i] > recoPt[plus])
            plus = i;
        }
      };

      auto nKinematicLeptons = 0, nIdLeptons = 0, nIsolationLeptons = 0;
      for (auto i = 0; i < *nReco; ++i) {
        TLorentzVector p4;
        p4.SetPtEtaPhiM(recoPt[i], recoEta[i], recoPhi[i], leptonMass);

        inclusiveLeptons.fill(p4, eventWeight);
        updatePair(i, iInclusiveMinus, iInclusivePlus);

        if (!passLeptonKinematics(p4))
          continue;
        kinematicLeptons.fill(p4, eventWeight);
        ++nKinematicLeptons;

        if (!passLeptonId(workingPoints, i))
          continue;
        idLeptons.fill(p4, eventWeight);
        ++nIdLeptons;

        if (!passLeptonIsolation(workingPoints, i))
          continue;
        isolationLeptons.fill(p4, eventWeight);
        ++nIsolationLeptons;
        updatePair(i, iSelectedMinus, iSelectedPlus);
      }

      // Multiplicity diagnostics include events with zero surviving leptons.
      inclusiveLeptons.h_nlepton.Fill(*nReco, eventWeight);
      kinematicLeptons.h_nlepton.Fill(nKinematicLeptons, eventWeight);
      idLeptons.h_nlepton.Fill(nIdLeptons, eventWeight);
      isolationLeptons.h_nlepton.Fill(nIsolationLeptons, eventWeight);

      if (iInclusiveMinus == -1 || iInclusivePlus == -1)
        continue;

      // ------------------------------------------------------------
      // Event environment after OS pairing. Reuse these values at every
      // subsequent Z selection stage within this centrality interval.
      // ------------------------------------------------------------
      const auto avgRho = usesRhoWeights ? weightedAvgRho : (rho ? computeAvgRho(rho.get()) : 0.0);
      const auto centrality = hiBin / 2.0;
      const auto vz = vertexZ ? **vertexZ : 0.0;

      // Preserve the existing Event/ histograms for backward compatibility.
      if (rho)
        hist.h_avg_rho.Fill(avgRho, eventWeight);
      if (centrality_bin)
        hist.h_centrality.Fill(centrality, eventWeight);

      const auto leptonP4 = [&](int i) {
        TLorentzVector p4;
        p4.SetPtEtaPhiM(recoPt[i], recoEta[i], recoPhi[i], leptonMass);
        return p4;
      };

      // Preserve the original inclusive candidate from all reconstructed
      // leptons, independently of the selected candidate used downstream.
      const TLorentzVector inclusiveZ = leptonP4(iInclusiveMinus) + leptonP4(iInclusivePlus);
      hist.zHistograms.at("Inclusive").fill(inclusiveZ, avgRho, centrality, vz, eventWeight);

      if (iSelectedMinus == -1 || iSelectedPlus == -1)
        continue;

      // Choose the highest-pT lepton of each charge among those passing
      // kinematics, ID and isolation. Use this same pair for Z and jet cuts.
      const TLorentzVector lMinus = leptonP4(iSelectedMinus);
      const TLorentzVector lPlus = leptonP4(iSelectedPlus);
      const TLorentzVector Z = lMinus + lPlus;

      hist.zHistograms.at("LeptonSelection").fill(Z, avgRho, centrality, vz, eventWeight);

      // Store the selected pair separately from the single-lepton diagnostics.
      auto& pairLeptons = hist.leptonHistograms.at("PairSelection");
      pairLeptons.fill(lMinus, eventWeight);
      pairLeptons.fill(lPlus, eventWeight);
      pairLeptons.h_nlepton.Fill(2, eventWeight);

      // Apply the Z mass and pT requirements separately to preserve diagnostics.
      if (Z.M() < zMassMin || Z.M() > zMassMax)
        continue;
      hist.zHistograms.at("MassSelection").fill(Z, avgRho, centrality, vz, eventWeight);

      if (Z.Pt() < zPtMin || Z.Pt() >= zPtMax)
        continue;
      hist.zHistograms.at("PtSelection").fill(Z, avgRho, centrality, vz, eventWeight);

      // ------------------------------------------------------------
      // Jet selection and Z + recoil jet distributions
      // ------------------------------------------------------------
      // Jet distributions conditional on the mass- and pT-selected Z candidate.

      const auto getJetObservables = [&](const JetCollection& jet, int i) {
        const auto rawpt = (*jet.rawpt)[i];
        const auto pt    = (*jet.pt)[i];
        const auto eta   = (*jet.eta)[i];
        const auto phi   = (*jet.phi)[i];

        TLorentzVector jetP4;
        jetP4.SetPtEtaPhiM(pt, eta, phi, 0.0);

        const auto deltaR_Zj = Z.DeltaR(jetP4);
        const auto deltaPhi_Zj = std::abs(Z.DeltaPhi(jetP4));
        const auto minDeltaR = std::min(lMinus.DeltaR(jetP4), lPlus.DeltaR(jetP4));

        return std::make_tuple(rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR);
      };

      const auto fillRankedJet = [&](JetHistograms& h, const JetCollection& jet, int i) {
        if (i == -1)
          return;

        const auto [rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR] = getJetObservables(jet, i);
        h.fill(rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR, eventWeight);
      };

      for (auto& [r, jet] : jets) {
        if (jet.reader) {
          const auto entry = fReader.GetCurrentEntry();
          // Centrality categories overlap. Reuse this entry for the next
          // category rather than advance the radius reader a second time.
          if (jet.reader->GetCurrentEntry() != entry &&
              jet.reader->SetEntry(entry) != TTreeReader::kEntryValid)
            throw std::runtime_error("Cannot read jet entry " + std::to_string(entry) +
                                     " for R0" + std::to_string(r));
        }
        const auto nref = **jet.nref;
        if (nref < 0)
          throw std::runtime_error("Negative jet multiplicity for R0" + std::to_string(r));
        if (jet.reader && (jet.rawpt->GetSize() != static_cast<size_t>(nref) ||
            jet.pt->GetSize() != static_cast<size_t>(nref) ||
            jet.eta->GetSize() != static_cast<size_t>(nref) ||
            jet.phi->GetSize() != static_cast<size_t>(nref)))
          throw std::runtime_error("Inconsistent reco jet multiplicity for R0" + std::to_string(r) +
              " entry=" + std::to_string(fReader.GetCurrentEntry()) +
              " nref=" + std::to_string(nref) +
              " rawpt=" + std::to_string(jet.rawpt->GetSize()) +
              " jtpt=" + std::to_string(jet.pt->GetSize()) +
              " jteta=" + std::to_string(jet.eta->GetSize()) +
              " jtphi=" + std::to_string(jet.phi->GetSize()));

        auto& jetHist = hist.jetHistograms.at(r);
        auto& inclusive = jetHist.histograms.at("Inclusive");
        auto& kinematic = jetHist.histograms.at("Kinematic");
        auto& cleaned = jetHist.histograms.at("LeptonCleaning");
        auto& leading = jetHist.histograms.at("Leading");
        auto& recoil = jetHist.histograms.at("Recoil");
        auto& leadingRecoil = jetHist.histograms.at("LeadingRecoil");
        auto& subLeadingRecoil = jetHist.histograms.at("SubLeadingRecoil");

        int nKinematic = 0;
        int nCleaned = 0;
        int nRecoil = 0;
        
        int iLeading = -1;
        int iLeadingRecoil = -1;
        int iSubleadingRecoil = -1;

        for (auto i = 0; i < nref; ++i) {
          const auto [rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR] = getJetObservables(jet, i);

          // Inclusive: all stored jets.
          inclusive.fill(rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR, eventWeight);

          // Kinematic selection: use stored PAT pt for now.
          // Analysis-level JEC and JER will precede this cut when introduced.
          if (pt < jetPtMin || std::abs(eta) > jetEtaMax)
            continue;
          ++nKinematic;
          kinematic.fill(rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR, eventWeight);

          // Lepton-jet cleaning (both leptons).
          if (minDeltaR < leptonJetDeltaRMin)
            continue;
          ++nCleaned;
          cleaned.fill(rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR, eventWeight);

          // Leading jet without a recoil requirement.
          if (iLeading == -1 || pt > (*jet.pt)[iLeading])
            iLeading = i;

          // Recoil selection.
          if (deltaPhi_Zj <= recoilDeltaPhiMin)
            continue;
          ++nRecoil;
          recoil.fill(rawpt, pt, eta, deltaR_Zj, deltaPhi_Zj, minDeltaR, eventWeight);

          // Leading and subleading recoil jets.
          if (iLeadingRecoil == -1 || pt > (*jet.pt)[iLeadingRecoil]) {
            iSubleadingRecoil = iLeadingRecoil;
            iLeadingRecoil = i;
          }
          else if (iSubleadingRecoil == -1 || pt > (*jet.pt)[iSubleadingRecoil]) {
            iSubleadingRecoil = i;
          }
        }

        // Fill the leading and subleading jet histograms.
        fillRankedJet(leading, jet, iLeading);
        fillRankedJet(leadingRecoil, jet, iLeadingRecoil);
        fillRankedJet(subLeadingRecoil, jet, iSubleadingRecoil);

        // Fill event-level jet multiplicities, including absent ranked jets.
        inclusive.h_njet.Fill(nref, eventWeight);
        kinematic.h_njet.Fill(nKinematic, eventWeight);
        cleaned.h_njet.Fill(nCleaned, eventWeight);
        leading.h_njet.Fill(iLeading != -1, eventWeight);
        recoil.h_njet.Fill(nRecoil, eventWeight);
        leadingRecoil.h_njet.Fill(iLeadingRecoil != -1, eventWeight);
        subLeadingRecoil.h_njet.Fill(iSubleadingRecoil != -1, eventWeight);

        // MC-only diagnostic after the reconstructed Z selection. Define
        // generator recoil relative to the selected reconstructed Z and
        // leptons. Unlike the reference unfolding, no truth-Z cuts yet.
        if (jetHist.matching) {
          const int ngen = **jet.ngen;
          if (ngen < 0 || jet.genpt->GetSize() != static_cast<size_t>(ngen) ||
              jet.geneta->GetSize() != static_cast<size_t>(ngen) ||
              jet.genphi->GetSize() != static_cast<size_t>(ngen))
            throw std::runtime_error("Inconsistent generator jet multiplicity for R0" + std::to_string(r) +
                " entry=" + std::to_string(fReader.GetCurrentEntry()) +
                " ngen=" + std::to_string(ngen) +
                " genpt=" + std::to_string(jet.genpt->GetSize()) +
                " geneta=" + std::to_string(jet.geneta->GetSize()) +
                " genphi=" + std::to_string(jet.genphi->GetSize()));
          if (!std::isfinite(avgRho))
            throw std::runtime_error("Non-finite rho in jet matching diagnostic");

          int iLeadingGenRecoil = -1;
          int iNearestGen = -1;
          double minDR = genMatchDeltaRMax;
          TLorentzVector recoLeadingP4;
          if (iLeadingRecoil != -1)
            recoLeadingP4.SetPtEtaPhiM((*jet.pt)[iLeadingRecoil], (*jet.eta)[iLeadingRecoil],
                                      (*jet.phi)[iLeadingRecoil], 0.0);

          for (int i = 0; i < ngen; ++i) {
            const double pt = (*jet.genpt)[i], eta = (*jet.geneta)[i], phi = (*jet.genphi)[i];
            if (!std::isfinite(pt) || !std::isfinite(eta) || !std::isfinite(phi))
              throw std::runtime_error("Non-finite generator jet kinematics");
            TLorentzVector genP4;
            genP4.SetPtEtaPhiM(pt, eta, phi, 0.0);

            // Match to the closest eligible gen jet, not merely to any gen
            // recoil in the cone. Keep the reference's loose match cuts.
            if (iLeadingRecoil != -1 && pt >= genMatchPtMin && std::abs(eta) <= genMatchEtaMax) {
              const auto dr = recoLeadingP4.DeltaR(genP4);
              if (dr < minDR) {
                minDR = dr;
                iNearestGen = i;
              }
            }

            if (pt < jetPtMin || std::abs(eta) > jetEtaMax ||
                std::min(lMinus.DeltaR(genP4), lPlus.DeltaR(genP4)) < leptonJetDeltaRMin ||
                std::abs(Z.DeltaPhi(genP4)) <= recoilDeltaPhiMin)
              continue;
            if (iLeadingGenRecoil == -1 || pt > (*jet.genpt)[iLeadingGenRecoil])
              iLeadingGenRecoil = i;
          }

          // A missing/wrong reconstructed leading recoil counts only in the denominator.
          if (iLeadingGenRecoil != -1)
            jetHist.matching->fill((*jet.genpt)[iLeadingGenRecoil], centrality, avgRho,
                                   iNearestGen == iLeadingGenRecoil, eventWeight);
        }

        // Final Z + leading recoil jet selection.
        if (iLeadingRecoil != -1)
          jetHist.zAfterRecoil.fill(Z, avgRho, centrality, vz, eventWeight);
      }
    }
  }
  const auto eventLoopEnd = Clock::now();
  const auto cpuEnd = std::clock();
  const auto bytesRead = TFile::GetFileBytesRead() - bytesReadStart;
  const auto readCalls = TFile::GetFileReadCalls() - readCallsStart;
  const auto loopWall = std::chrono::duration<double>(eventLoopEnd - eventLoopStart).count();

  reportTiming("Event loop", eventLoopStart, eventLoopEnd);
  std::cout << "[Profile] Events processed: " << normalization.nEvents << std::endl;
  if (cpuStart != static_cast<std::clock_t>(-1) && cpuEnd != static_cast<std::clock_t>(-1)) {
    const auto cpuSeconds = static_cast<double>(cpuEnd - cpuStart) / CLOCKS_PER_SEC;
    std::cout << "[Profile] Event loop CPU: " << cpuSeconds << " s" << std::endl;
    if (loopWall > 0) {
      std::cout << "[Profile] CPU / wall: " << 100.0 * cpuSeconds / loopWall << " %" << std::endl;
      std::cout << "[Profile] Wall minus process CPU: " << loopWall - cpuSeconds
                << " s (not a direct I/O wait measurement)" << std::endl;
    }
  }

  std::cout << "[Profile] TTreeReader::Next calls (including final call): " << nextCalls << std::endl;
  std::cout << "[Profile] TTreeReader::Next wall: " << nextWall << " s" << std::endl;
  std::cout << "[Profile] First-entry Next calls (including first file): " << fileStarts << std::endl;
  std::cout << "[Profile] First-entry Next wall (subset of Next): " << fileStartNextWall
            << " s; max " << maxFileStartNextWall << " s" << std::endl;
  std::cout << "[Profile] Other Next wall: " << nextWall - fileStartNextWall << " s" << std::endl;
  std::cout << "[Profile] Outside Next wall (body + profiling): " << loopWall - nextWall
            << " s" << std::endl;

  // ROOT process-wide deltas include the reads from every active friend
  // chain. They are not counts of XRootD requests or wire bytes.
  std::cout << "[Profile] ROOT bytes read: " << bytesRead << " ("
            << bytesRead / 1.e6 << " MB)" << std::endl;
  std::cout << "[Profile] ROOT read calls: " << readCalls << std::endl;
  if (readCalls > 0)
    std::cout << "[Profile] Mean bytes per ROOT read call: "
              << static_cast<double>(bytesRead) / readCalls << std::endl;
  if (loopWall > 0) {
    std::cout << "[Profile] ROOT read throughput: " << bytesRead / (1.e6 * loopWall)
              << " MB/s (event-loop wall)" << std::endl;
    std::cout << "[Profile] Event throughput: " << normalization.nEvents / loopWall
              << " events/s" << std::endl;
  }

  std::cout << "[Profile] Read caches at input-file ends (actual buffer sizes):" << std::endl;
  for (const auto& [name, profile] : cacheProfiles) {
    std::cout << "[Profile]   " << name << ": " << profile.withCache << "/"
              << profile.samples << " snapshots with cache";
    if (profile.withCache > 0)
      std::cout << "; min/max buffer " << profile.minBuffer / 1.e6 << "/"
                << profile.maxBuffer / 1.e6 << " MB";
    std::cout << std::endl;
  }

  // ============================================================
  // 7. Event-loop validation and ROOT output
  // ============================================================

  // Do not write partial histograms if a later file fails reader setup.
  if (normalization.nEvents != total_events)
    throw std::runtime_error("Incomplete inclusive event loop");

  if (requireTrigger) {
    if (nTriggerPassed == 0)
      throw std::runtime_error("No events passed the required trigger");
    std::cout << (isData ? "Data" : "MC") << " trigger passed: "
              << nTriggerPassed << " / " << normalization.nEvents
              << "; sum of passing weights: " << sumTriggerPassedGenWeights << std::endl;
  }

  const std::string correction_label = corrected_electrons ? "corrected" : "uncorrected";
  TString outputName = Form(
      "inclusive_%s_%s_%s_%s%s%s%s.root",
      collision_type,
      sample_name,
      lepton.c_str(),
      correction_label.c_str(),
      requireTrigger ? "_HLT" : "",
      useInclusiveRhoNormalization ? "_rhoVzWeightedByCentralityInclusiveRho" :
      useCentralityDependentWeights ? "_rhoVzWeightedByCentrality" :
      eventWeights ? eventWeights->suffix().c_str() : "",
      studyJetMatching ? "_jetMatching" : "");

  const auto outputStart = Clock::now();
  TFile output(outputName, "RECREATE");
  if (output.IsZombie())
    throw std::runtime_error("Cannot create inclusive output file");

  // Sample normalization and analysis configuration, written once per output file.
  auto* metadataDir = output.mkdir("Metadata");
  if (!metadataDir)
    throw std::runtime_error("Cannot create normalization metadata directory");
  metadataDir->cd();
  normalization.write();

  // Configuration describes the actual analyzer input, not upstream foresting cuts.
  TNamed("collisionType", collision_type).Write();
  TNamed("collisionSystem", isPbPb ? "PbPb" : "pp").Write();
  // Only assign an energy for collision configurations with a known value.
  if (collision_name == "PbPb23" || collision_name == "PbPb24" ||
      collision_name == "ppref24")
    TParameter<double>("collisionEnergyTeV", 5.36).Write();
  TNamed("sampleName", sample_name).Write();
  TNamed("leptonChannel", lepton.c_str()).Write();
  TParameter<int>("isData", isData).Write();
  TParameter<int>("correctedElectrons", isElectron && corrected_electrons).Write();
  TNamed("leptonTree", leptonTree).Write();
  TNamed("inputFileList", input_file_list.c_str()).Write();
  TParameter<int>("studyJetMatching", studyJetMatching).Write();
  TParameter<Long64_t>("nEmptyFiles", nEmptyFiles).Write();
  // Keep the explicit trigger selection separate from shared offline cuts.
  TNamed("mcTriggerPath", isData ? "" : triggerPath.c_str()).Write();
  TNamed("dataTriggerPath", isData ? triggerPath.c_str() : "").Write();
  if (isData && requireTrigger) {
    TParameter<Long64_t>("nFilesWithoutDataTrigger", nFilesWithoutDataTrigger).Write();
    TParameter<Long64_t>("nEntriesWithoutDataTrigger", nEntriesWithoutDataTrigger).Write();
  }
  if (requireTrigger) {
    TParameter<Long64_t>("nTriggerPassed", nTriggerPassed).Write();
    TParameter<double>("sumTriggerPassedGenWeights", sumTriggerPassedGenWeights).Write();
  }
  TNamed("eventWeight", isData ? "unit" :
      useCentralityDependentWeights ? "generator weight * rho * vz (by centrality)" :
      eventWeights ? eventWeights->description().c_str() : "generator weight").Write();
  if (eventWeights) {
    TNamed("eventWeightFile", eventWeightFile).Write();
    TNamed("eventWeightSourceHistogram", eventWeights->sourceHistogram().c_str()).Write();
    TNamed("eventWeightSourceDataFile", eventWeights->sourceDataFile().c_str()).Write();
    TNamed("eventWeightSourceMCFile", eventWeights->sourceMCFile().c_str()).Write();
  } else if (useCentralityDependentWeights) {
    TNamed("rhoNormalization", weightsCen0_30->rhoNormalization().c_str()).Write();
    const auto writeClassWeightMetadata = [](const char* stage, const char* fileName,
                                            const EventWeights& weights) {
      const std::string suffix = std::string("_") + stage;
      TNamed(("eventWeightFile" + suffix).c_str(), fileName).Write();
      TNamed(("eventWeightSourceHistogram" + suffix).c_str(), weights.sourceHistogram().c_str()).Write();
      TNamed(("eventWeightSourceDataFile" + suffix).c_str(), weights.sourceDataFile().c_str()).Write();
      TNamed(("eventWeightSourceMCFile" + suffix).c_str(), weights.sourceMCFile().c_str()).Write();
      TNamed(("eventWeightSourceMCRhoHistogram" + suffix).c_str(), weights.rhoMCSourceHistogram().c_str()).Write();
      TNamed(("eventWeight" + suffix).c_str(), weights.description().c_str()).Write();
    };
    writeClassWeightMetadata("Cen0_30", eventWeightFileCen0_30, *weightsCen0_30);
    writeClassWeightMetadata("Cen30_80", eventWeightFileCen30_80, *weightsCen30_80);
    TNamed("eventWeight_Cen80_100", "generator weight").Write();
    TNamed("eventWeight_Cen0_100", "same event weights as the exclusive centrality intervals").Write();
  }
  output.cd();

  // Selection descriptions use the same thresholds as the event loop.
  // Describe object categories separately from event requirements: in
  // particular, multiplicity histograms include events with zero objects.
  const SelectionList inclusiveLeptonSelections = {
      "All reconstructed leptons"};
  SelectionList leptonKinematicSelections = {
      Form("p_{T}^{%s} > %g GeV", lepton_name.c_str(), leptonPtMin)};
  if (isMuon)
    leptonKinematicSelections.push_back(Form("|#eta^{#mu}| < %g", muonEtaMax));

  auto leptonIdSelections = leptonKinematicSelections;
  leptonIdSelections.push_back("Lepton ID: " + idName);
  auto leptonIsolationSelections = leptonIdSelections;
  leptonIsolationSelections.push_back("Lepton isolation: " + isolationName);

  const SelectionList osPairSelections = {
      "Opposite-sign pair (highest p_{T} per charge)"};
  auto selectedPairSelections = leptonIsolationSelections;
  selectedPairSelections.push_back("Opposite-sign pair (highest p_{T} per charge among passing leptons)");

  const std::map<std::string, SelectionList> leptonSelections = {
      {"Inclusive", inclusiveLeptonSelections},
      {"Kinematic", leptonKinematicSelections},
      {"ID", leptonIdSelections},
      {"Isolation", leptonIsolationSelections},
      {"PairSelection", selectedPairSelections}};
  auto zMassSelections = selectedPairSelections;
  zMassSelections.push_back(Form("%g #leq m_{%s} #leq %g GeV",
                                 zMassMin, pair_label.c_str(), zMassMax));
  auto zPtSelections = zMassSelections;
  zPtSelections.push_back(Form("%g #leq p_{T}^{Z} < %g GeV", zPtMin, zPtMax));
  const std::map<std::string, SelectionList> zSelections = {
      {"Inclusive", osPairSelections},
      {"LeptonSelection", selectedPairSelections},
      {"MassSelection", zMassSelections},
      {"PtSelection", zPtSelections}};

  auto jetKinematicSelections = zPtSelections;
  jetKinematicSelections.push_back(Form("p_{T}^{jet} #geq %g GeV", jetPtMin));
  jetKinematicSelections.push_back(Form("|#eta^{jet}| #leq %g", jetEtaMax));
  auto jetCleanedSelections = jetKinematicSelections;
  jetCleanedSelections.push_back(
      Form("min #Delta R_{lj} #geq %g", leptonJetDeltaRMin));
  auto jetLeadingSelections = jetCleanedSelections;
  jetLeadingSelections.push_back("Jet category: leading (highest p_{T})");
  auto jetRecoilSelections = jetCleanedSelections;
  jetRecoilSelections.push_back(
      Form("|#Delta#phi_{Zj}| > %g#pi", recoilDeltaPhiMin / TMath::Pi()));
  auto jetLeadingRecoilSelections = jetRecoilSelections;
  jetLeadingRecoilSelections.push_back("Jet category: leading recoil");
  auto jetSubLeadingRecoilSelections = jetRecoilSelections;
  jetSubLeadingRecoilSelections.push_back("Jet category: subleading recoil");

  const std::map<std::string, SelectionList> jetSelections = {
      {"Inclusive", zPtSelections},
      {"Kinematic", jetKinematicSelections},
      {"LeptonCleaning", jetCleanedSelections},
      {"Leading", jetLeadingSelections},
      {"Recoil", jetRecoilSelections},
      {"LeadingRecoil", jetLeadingRecoilSelections},
      {"SubLeadingRecoil", jetSubLeadingRecoilSelections}};

  auto zJetSelections = jetRecoilSelections;
  zJetSelections.push_back("At least one recoil jet");

  for (auto& [cenStage, hist] : centralityHistograms) {
    auto* centralityDir = output.mkdir(cenStage.c_str());

    SelectionList centralitySelections;
    if (isPbPb) {
      const auto& [min, max] = activeCentralityStages.at(cenStage);
      centralitySelections.push_back(Form("Centrality %d-%d%%", min, max));
      for (const auto& filter : eventFilterNames)
        centralitySelections.push_back(filter + " > 0");
      centralitySelections.push_back(Form("|v_{z}| #leq %g cm", vertexZMax));
    }

    // Repeat the complete selection list in each physics directory so that
    // consumers do not need to reconstruct dependencies from the path.
    const auto writeStageSelections = [&](const SelectionList& stageSelections, int r = 0) {
      auto selections = centralitySelections;
      if (r > 0)
        selections.push_back(Form("anti-#it{k}_{T} PF jets, R = %.1f", r / 10.));
      selections.insert(selections.end(), stageSelections.begin(), stageSelections.end());
      writeSelections(selections);
    };

    // ------------------------------------------------------------
    // Event-level output
    // ------------------------------------------------------------
    if (isPbPb) {
      centralityDir->mkdir("Event")->cd();
      writeStageSelections(osPairSelections);
      hist.h_avg_rho.Write();
      hist.h_centrality.Write();
    }

    // ------------------------------------------------------------
    // Z candidate output
    // ------------------------------------------------------------
    auto* zDir = centralityDir->mkdir("Z");
    for (const auto& stage : zStages) {
      auto* stageDir = zDir->mkdir(stage.c_str());
      stageDir->cd();

      if (stage=="JetSelection" && !jets.empty()){
        for (auto& [r, jetHist] : hist.jetHistograms) {
          stageDir->mkdir(Form("R0%d", r))->cd();
          writeStageSelections(zJetSelections, r);
          jetHist.zAfterRecoil.write();
        }
      }
      else {
        if (stage == "JetSelection")
          writeStageSelections({"No jet collection available; histogram not filled"});
        else
          writeStageSelections(zSelections.at(stage));
        hist.zHistograms.at(stage).write();
      }
    }

    // ------------------------------------------------------------
    // Lepton output
    // ------------------------------------------------------------
    auto* leptonDir = centralityDir->mkdir("Leptons");
    for (const auto& stage : leptonStages) {
      leptonDir->mkdir(stage.c_str())->cd();
      writeStageSelections(leptonSelections.at(stage));
      hist.leptonHistograms.at(stage).write();
    }

    // ------------------------------------------------------------
    // Working-point passing fractions (MC)
    // ------------------------------------------------------------
    if (!isData) {
      auto* efficiencyDir = leptonDir->mkdir("Efficiency");
      efficiencyDir->cd();
      const SelectionList wpSelections = {"Reconstructed leptons before kinematic and pair selections"};
      writeStageSelections(wpSelections);

      hist.h_total_eta.Write();
      hist.h_total_pt.Write();

      for (auto& [name, wp] : hist.workingPointHistograms) {
        TH1D h_effic_eta(wp.h_pass_eta);
        h_effic_eta.SetDirectory(nullptr);
        h_effic_eta.SetName(("h_effic_" + name + "_eta_" + lepton_label).c_str());
        h_effic_eta.SetTitle((";#eta^{" + lepton_name + "};Efficiency").c_str());
        h_effic_eta.Divide(&wp.h_pass_eta, &hist.h_total_eta, 1., 1., "B");

        TH1D h_effic_pt(wp.h_pass_pt);
        h_effic_pt.SetDirectory(nullptr);
        h_effic_pt.SetName(("h_effic_" + name + "_pt_" + lepton_label).c_str());
        h_effic_pt.SetTitle((";p_{T}^{" + lepton_name + "} [GeV];Efficiency").c_str());
        h_effic_pt.Divide(&wp.h_pass_pt, &hist.h_total_pt, 1., 1., "B");

        // Group working points by ID/isolation family.
        const char* family = name.find("MVAId") == 0 ? "MVAId" :
                            name.find("MVAIso") == 0 ? "MVAIso" :
                            name.find("CutId") == 0 ? "CutId" : "TightID";

        auto* familyDir = efficiencyDir->GetDirectory(family);
        if (!familyDir) {
          familyDir = efficiencyDir->mkdir(family);
          familyDir->cd();
          writeStageSelections(wpSelections);
        }

        familyDir->cd();
        wp.h_pass_eta.Write();
        wp.h_pass_pt.Write();
        h_effic_eta.Write();
        h_effic_pt.Write();
      }
    }

    // ------------------------------------------------------------
    // Jet output by radius and selection stage
    // ------------------------------------------------------------
    if (!hist.jetHistograms.empty()) {
      auto* jetDir = centralityDir->mkdir("Jets");

      for (auto& [r, jetHist] : hist.jetHistograms) {
        auto* radiusDir = jetDir->mkdir(Form("R0%d", r));

        for (const auto& stage : jetStages) {
          radiusDir->mkdir(stage.c_str())->cd();
          writeStageSelections(jetSelections.at(stage), r);
          jetHist.histograms.at(stage).write();
        }
        if (jetHist.matching) {
          radiusDir->mkdir("Matching")->cd();
          auto selections = zPtSelections;
          selections.push_back(Form("Leading gen jet: p_{T} #geq %g GeV, |#eta| #leq %g", jetPtMin, jetEtaMax));
          selections.push_back(Form("Gen recoil relative to reconstructed Z/leptons: min #Delta R_{lj} #geq %g, |#Delta#phi_{Zj}| > %g#pi", leptonJetDeltaRMin, recoilDeltaPhiMin / TMath::Pi()));
          selections.push_back("Denominator includes missing reconstructed recoil; no truth-Z selection");
          selections.push_back(Form("Numerator: selected leading reco recoil closest eligible gen jet (p_{T} #geq %g GeV, |#eta| #leq %g, #Delta R < %g) is leading gen recoil", genMatchPtMin, genMatchEtaMax, genMatchDeltaRMax));
          selections.push_back("Reco jet momentum: stored PAT pT; no analysis-level JEC/JER");
          writeStageSelections(selections, r);
          jetHist.matching->write();
        }
      }
    }
  }
  output.cd();
  output.Close();
  const auto outputEnd = Clock::now();
  reportTiming("ROOT output", outputStart, outputEnd);
  reportTiming("Total analysis", analysisStart, outputEnd);
}
