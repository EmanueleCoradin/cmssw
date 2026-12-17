// Structural and basket-level validation of PbPb23 dielectron HiForest inputs.
// root -l -b -q 'validateForest.C("samples/input.txt","samples/output",true)'
// Third argument: isMC; fourth: require generator jets (MC only).
#include <TFile.h>
#include <TTree.h>
#include <TBranch.h>
#include <TBasket.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <map>
#include <vector>
#include <string>
#include <stdexcept>

void validateForest(const char* list, const char* prefix,
                    bool isMC = true, bool requireGenJets = true)
{
    std::map<std::string, std::vector<std::string>> trees = {
        {"ggHiNtuplizerCorrected/EventTree",
         {"nEle", "elePt", "eleEta", "elePhi", "eleCharge",
          "eleMVAIdWP80", "eleMVAIdWP85", "eleMVAIdWP90", "eleMVAIdWP95",
          "eleMVAIsoWP80", "eleMVAIsoWP85", "eleMVAIsoWP90", "eleMVAIsoWP95",
          "eleCutIdWP70", "eleCutIdWP80", "eleCutIdWP90", "eleCutIdWP95"}},
        {"hiEvtAnalyzer/HiTree", {"hiBin", "vz"}},
        {"skimanalysis/HltTree", {"pprimaryVertexFilter",
          "pclusterCompatibilityFilter", "pphfCoincFilter2Th4"}},
        {"hltanalysis/HltTree", {"HLT_HIEle20Gsf_v10"}},
        {"hiFJRhoAnalyzerFinerBins/t", {"rho"}}
    };
    if (isMC) trees["hiEvtAnalyzer/HiTree"].push_back("weight");
    for (int r : {2, 3, 4}) {
        auto& branches = trees["akCs" + std::to_string(r) + "PFJetAnalyzer/t"];
        branches = {"nref", "rawpt", "jtpt", "jteta", "jtphi"};
        if (isMC && requireGenJets)
            branches.insert(branches.end(), {"ngen", "genpt", "geneta", "genphi"});
    }

    const std::string goodPath = std::string(prefix) + "_basket_validated.txt";
    const std::string badPath = std::string(prefix) + "_basket_failed.txt";
    if (list == goodPath || list == badPath)
        throw std::runtime_error("Input and output lists must differ");
    std::ifstream input(list);
    if (!input) throw std::runtime_error("Cannot open input list");
    std::ofstream good(goodPath), bad(badPath);
    if (!good || !bad) throw std::runtime_error("Cannot open output lists");

    std::string path;
    int total = 0, failed = 0, unknownEvents = 0;
    Long64_t goodEvents = 0, badEvents = 0;
    while (std::getline(input, path)) {
        if (path.empty()) continue;
        ++total;
        std::string reason;
        Long64_t entries = -1;
        std::unique_ptr<TFile> f(TFile::Open(path.c_str(), "READ"));
        if (!f || f->IsZombie() || f->TestBit(TFile::kRecovered)) {
            reason = "Invalid ROOT file";
        } else {
            auto* ele = f->Get<TTree>("ggHiNtuplizerCorrected/EventTree");
            if (!ele) reason = "Missing electron tree";
            else entries = ele->GetEntries();
        }

        for (const auto& [treePath, branches] : trees) {
            if (!reason.empty()) break;
            auto* t = f->Get<TTree>(treePath.c_str());
            if (!t || t->GetEntries() != entries) {
                reason = "Missing or inconsistent tree: " + treePath;
                break;
            }
            for (const auto& name : branches) {
                auto* branch = t->GetBranch(name.c_str());
                if (!branch || branch->GetEntries() != entries) {
                    reason = "Missing or inconsistent branch: " + treePath + "/" + name;
                    break;
                }
                for (int i = 0; i < branch->GetWriteBasket(); ++i) {
                    auto* basket = branch->GetBasket(i);
                    if (!basket || basket->IsZombie()) {
                        reason = "Unreadable basket: " + treePath + "/" + name
                                 + " basket=" + std::to_string(i);
                        break;
                    }
                }
                if (!reason.empty()) break;
            }
        }

        if (reason.empty()) {
            good << path << '\n';
            goodEvents += entries;
        } else {
            bad << path << '\n';
            ++failed;
            if (entries >= 0) badEvents += entries;
            else ++unknownEvents;
            std::cout << "[BAD] " << path << "\n      " << reason << std::endl;
        }
        if (total % 25 == 0)
            std::cout << "Checked: " << total << " | Failed: " << failed << std::endl;
    }
    good.flush();
    bad.flush();
    if (input.bad() || !good || !bad)
        throw std::runtime_error("Error reading or writing sample lists");
    std::cout << "Total: " << total << " | Valid: " << total - failed
              << " | Failed: " << failed
              << "\nValid events: " << goodEvents
              << "\nExcluded events (known): " << badEvents
              << "\nFailed files with unknown event count: " << unknownEvents << std::endl;
    if (!total) throw std::runtime_error("Empty input list");
}
