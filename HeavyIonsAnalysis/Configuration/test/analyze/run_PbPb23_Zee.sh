#!/usr/bin/env bash
# Full PbPb23 dielectron Data/DY workflow. Run in the configured CMSSW environment.
set -Eeuo pipefail

usage() {
    cat <<'HELP'
Usage: bash run_PbPb23_Zee.sh [DATA_LIST [DY_LIST]]

DATA_LIST: full v3 HLT data manifest (default: samples/samples_PbPb23_DATA_full_v3.txt).
DY_LIST:   basket-validated MC manifest (default: samples/DY_full_basket_validated.txt).

Environment overrides:
  JOBS=32 SHARDS=32                  DY workers and disjoint file groups, for both passes
  LUMI_PB                            override recorded lumi in pb^-1 (default: normalization.tsv)
  XSEC_PB                            override nominal NN DY cross section in pb (default: normalization.tsv)
  NUCLEAR_SCALING                    override PbPb inclusive A^2 (default: normalization.tsv)
  EXPORT_PDF=0                       ROOT canvases only; set 1 to also export PDFs
  OUTPUT_PARENT=production_runs      parent of unique, non-overwriting run directories

For a partial data sample, supply its appropriate recorded LUMI_PB.
Run from the analysis directory after cmsenv; both DY passes use the same
snapshot of the validated list. Data is processed with one worker and shard.
The rho/vz weights and comparison-only yield matching use MassSelection.
HELP
}
if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then usage; exit 0; fi
if (( $# > 2 )); then usage >&2; exit 2; fi

analysis_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data_list=$(realpath -e -- "${1:-$analysis_dir/samples/samples_PbPb23_DATA_full_v3.txt}")
dy_list=$(realpath -e -- "${2:-$analysis_dir/samples/DY_full_basket_validated.txt}")
cd -- "$analysis_dir"

jobs=${JOBS:-32}
shards=${SHARDS:-32}
registry="$analysis_dir/normalization.tsv"
# Same registry and adoption statuses as stack/StackConfig_Zll.h.
normalization_value() {
    awk -F '\t' -v kind="$1" -v key="$2" '
        NR > 1 && $1 == kind && $2 == key {
            count++; value=$3
            if ($5 !~ /^(nominal|recorded|estimated|assumed)$/) invalid=1
        }
        END {
            if (count != 1 || invalid || value == "" || value == "NA") {
                print "Missing, duplicate or unadopted normalization: " key > "/dev/stderr"
                exit 1
            }
            print value
        }
    ' "$registry"
}
default_lumi=$(normalization_value lumi_pb PbPb23_ElectronV10Full)
default_xsec=$(normalization_value xsec_pb PbPb23_DYto2L2Jets)
default_nuclear=$(normalization_value nuclear PbPb23_A2)
lumi=${LUMI_PB:-$default_lumi}
xsec=${XSEC_PB:-$default_xsec}
nuclear=${NUCLEAR_SCALING:-$default_nuclear}
pdf=${EXPORT_PDF:-0}

[[ $jobs =~ ^[1-9][0-9]*$ && $shards =~ ^[1-9][0-9]*$ ]] ||
    { echo "JOBS and SHARDS must be positive integers" >&2; exit 2; }
case "$pdf" in
    0) pdf_arg=false ;;
    1) pdf_arg=true ;;
    *) echo "EXPORT_PDF must be 0 or 1" >&2; exit 2 ;;
esac
for cmd in root hadd python3; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd; run cmsenv first" >&2; exit 2; }
done
# Fail before launching long jobs for an invalid list or normalization.
python3 - "$data_list" "$dy_list" "$lumi" "$xsec" "$nuclear" <<'PY'
import math
from pathlib import Path
import sys
import ROOT
for path in sys.argv[1:3]:
    files = [line for line in Path(path).read_text().splitlines() if line]
    if not files or len(files) != len(set(files)):
        raise SystemExit(f"Empty or duplicate inputs in {path}")
for value in sys.argv[3:]:
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise SystemExit(f"Invalid normalization: {value}")
PY

# Each run has its own output set, logs, manifests and parallel-run artifacts.
mkdir -p -- "${OUTPUT_PARENT:-production_runs}"
parent=$(cd -- "${OUTPUT_PARENT:-production_runs}" && pwd)
run_dir=$(mktemp -d "$parent/PbPb23_Zee_MassSelection.XXXXXXXX")
trap 'echo "Workflow failed (line $LINENO); inspect $run_dir/logs" >&2' ERR
mkdir -- "$run_dir/logs"
cp -- "$data_list" "$run_dir/data_list.txt"
cp -- "$dy_list" "$run_dir/dy_list.txt"
cp -- "$registry" "$run_dir/normalization.tsv"
data_list="$run_dir/data_list.txt"
dy_list="$run_dir/dy_list.txt"

export ROOT_TTREECACHE_SIZE=1
data="$run_dir/inclusive_PbPb23_data_full_v3_IDIso_electron_corrected_HLT.root"
raw="$run_dir/inclusive_PbPb23_signal_DY_v2_full_IDIso_electron_corrected_HLT_jetMatching.root"
weighted="$run_dir/inclusive_PbPb23_signal_DY_v2_full_IDIso_electron_corrected_HLT_rhoVzWeightedByCentralityInclusiveRho_jetMatching.root"
weight_prefix="$run_dir/weights_rho_vz_MassSelection"
w0="${weight_prefix}_Cen0_30.root"
w1="${weight_prefix}_Cen30_80.root"

{
    echo "Run directory: $run_dir"
    git rev-parse HEAD 2>/dev/null || true
    printf 'Data list: %s\nDY list: %s\nDY jobs: %s; shards: %s\nLumi [pb^-1]: %s; xsec [pb]: %s; nuclear scaling: %s\nPDF: %s\n' \
        "$data_list" "$dy_list" "$jobs" "$shards" "$lumi" "$xsec" "$nuclear" "$pdf"
    sha256sum -- "$data_list" "$dy_list" "$run_dir/normalization.tsv"
} | tee "$run_dir/run.txt"

stage() {
    local name=$1
    shift
    echo "========== $name =========="
    "$@" 2>&1 | tee "$run_dir/logs/$name.log"
}

# Encode strings for ROOT's C++ macro invocation, not shell evaluation.
cpp_string() {
    python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"
}

# ROOT can sometimes return zero after an interpreter error; require intact
# output files and representative expected objects, not just exit status.
check_root() {
    python3 - "$@" <<'PY'
import sys
import ROOT
ROOT.gROOT.SetBatch(True)
f = ROOT.TFile.Open(sys.argv[1], "READ")
if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered):
    raise SystemExit(f"Invalid ROOT output: {sys.argv[1]}")
for key in sys.argv[2:]:
    if not f.Get(key):
        raise SystemExit(f"Missing {key} in {sys.argv[1]}")
f.Close()
PY
}

common=(--collision PbPb23 --lepton electron --corrected-electrons --work-dir "$run_dir/parallel_runs")
dy_args=(--sample-name signal_DY_v2_full_IDIso --input-list "$dy_list" --study-jet-matching --jobs "$jobs" --shards "$shards")

stage 01_data python3 run_parallel_Zll.py "${common[@]}" \
    --sample-name data_full_v3_IDIso --input-list "$data_list" --jobs 1 --shards 1 --output "$data"
stage 02_dy_raw python3 run_parallel_Zll.py "${common[@]}" "${dy_args[@]}" --output "$raw"

stage 03_weights root -l -b -q \
    "weights_MC/derive_weights_Zll.C($(cpp_string "$data"),$(cpp_string "$raw"),$(cpp_string "$weight_prefix"))"
check_root "$w0" h_weight_rho h_weight_vz Metadata/sourceHistogram Metadata/rhoNormalization
check_root "$w1" h_weight_rho h_weight_vz Metadata/sourceHistogram Metadata/rhoNormalization

stage 04_dy_weighted python3 run_parallel_Zll.py "${common[@]}" "${dy_args[@]}" \
    --weight-file-cen0-30 "$w0" --weight-file-cen30-80 "$w1" --output "$weighted"

stack() {
    local stage_name=$1 mc=$2 output=$3 reference=${4:-}
    local expr="stack/h_stack_Zll.C($(cpp_string "$data"),$(cpp_string "$mc"),$lumi,$xsec,$nuclear,$(cpp_string "$output"),$pdf_arg,$(cpp_string "$reference"))"
    stage "$stage_name" root -l -b -q "$expr"
    grep -Eq '^Produced [1-9][0-9]* / [0-9]+ canvases in ' "$run_dir/logs/$stage_name.log"
    check_root "$output" Cen0_30/Z/MassSelection/h_avg_rho Cen30_80/Z/MassSelection/h_vz
}

stack 05_stack_raw "$raw" "$run_dir/stack_raw.root"
# Match the uncorrected class yields to corrected MC at MassSelection only;
# this affects the comparison plots, not the uncorrected analysis file.
stack 06_stack_yield_matched "$raw" "$run_dir/stack_yield_matched.root" "$weighted"
stack 07_stack_weighted "$weighted" "$run_dir/stack_rhoVzWeighted.root"

echo "Workflow completed: $run_dir"
