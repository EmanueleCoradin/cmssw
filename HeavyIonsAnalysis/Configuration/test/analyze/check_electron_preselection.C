#include <TChain.h>
#include <TTreeReader.h>
#include <TTreeReaderArray.h>

#include <iostream>
#include <fstream>
#include <string>

void check_electron_preselection(
    const char* fileList = "samples_PbPb23_MC_test2.txt") {

    TChain chain("ggHiNtuplizer/EventTree");

    std::ifstream input(fileList);
    if (!input) {
        std::cerr << "Cannot open " << fileList << std::endl;
        return;
    }

    std::string path;
    while (std::getline(input, path)) {
        if (!path.empty())
            chain.Add(path.c_str());
    }

    TTreeReader reader(&chain);

    TTreeReaderArray<Float_t> elePt(reader, "eleRawPt");
    TTreeReaderArray<Int_t> eleCharge(reader, "eleCharge");

    Long64_t nTotal = 0;
    Long64_t nTwoEle = 0;
    Long64_t nOS = 0;
    Long64_t nOS15 = 0;
    Long64_t nOS20 = 0;

    while (reader.Next()) {
        ++nTotal;

        if (elePt.GetSize() < 2)
            continue;

        ++nTwoEle;

        float ptPlus = -1.;
        float ptMinus = -1.;

        for (unsigned int i = 0; i < elePt.GetSize(); ++i) {
            if (eleCharge[i] == +1 && elePt[i] > ptPlus)
                ptPlus = elePt[i];

            if (eleCharge[i] == -1 && elePt[i] > ptMinus)
                ptMinus = elePt[i];
        }

        if (ptPlus < 0 || ptMinus < 0)
            continue;

        ++nOS;

        if (ptPlus > 15. && ptMinus > 15.)
            ++nOS15;

        if (ptPlus > 20. && ptMinus > 20.)
            ++nOS20;
    }

    auto report = [&](const char* label, Long64_t n) {
        std::cout << label << ": " << n
                  << " (" << (nTotal ? 100.0*n/nTotal : 0.)
                  << "%)" << std::endl;
    };

    report("Total events", nTotal);
    report("At least two electrons", nTwoEle);
    report("Opposite-sign pair", nOS);
    report("OS pair, pT > 15 GeV", nOS15);
    report("OS pair, pT > 20 GeV", nOS20);
}

