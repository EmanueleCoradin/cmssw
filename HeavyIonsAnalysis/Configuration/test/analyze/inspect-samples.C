TChain data("ggHiNtuplizer/EventTree");
std::ifstream input("samples_PbPb23_DATA_test2.txt");
std::string path;
while (std::getline(input,path)) { if (!path.empty()) data.Add(path.c_str()); }
std::cout << data.GetEntries() << std::endl;
