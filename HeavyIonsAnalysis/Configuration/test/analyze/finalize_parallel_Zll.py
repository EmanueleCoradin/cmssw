#!/usr/bin/env python3
"""Finalize a successful hadd of disjoint Zll analysis outputs (PyROOT).

Run from the analysis directory, with the original input lists available.
The raw hadd output and all shard files are left untouched.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


ADDITIVE = {
    "nEvents", "nPositiveWeights", "nNegativeWeights", "nZeroWeights",
    "sumGenWeights", "sumGenWeights2", "nEmptyFiles", "nTriggerPassed",
    "sumTriggerPassedGenWeights", "nFilesWithoutDataTrigger",
    "nEntriesWithoutDataTrigger",
}
CONSTANT_PARAMETERS = {
    "collisionEnergyTeV", "isData", "correctedElectrons", "studyJetMatching",
}
PROVENANCE = {"sampleName", "inputFileList"}
EFFICIENCY = re.compile(r"h_effic_(.+)_(eta|pt)_(ee|mumu)$")
TOLERANCE = dict(rel_tol=1e-10, abs_tol=1e-7)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def open_root(path, mode="READ"):
    f = ROOT.TFile.Open(str(path), mode)
    if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered):
        if f:
            f.Close()
        raise RuntimeError(f"Cannot open intact ROOT file: {path}")
    return f


def get(f, path):
    obj = f.Get(path)
    require(bool(obj), f"Missing object {path} in {f.GetName()}")
    return obj


def inventory(directory, prefix=""):
    """List object paths and classes, taking the latest key cycle."""
    latest = {}
    for key in directory.GetListOfKeys():
        name = str(key.GetName())
        cycle = int(key.GetCycle())
        if name not in latest or cycle > latest[name][0]:
            latest[name] = (cycle, str(key.GetClassName()))
    result = {}
    for name, (_, cls) in latest.items():
        path = prefix + name
        if cls.startswith("TDirectory"):
            subdir = directory.GetDirectory(name)
            require(bool(subdir), f"Missing directory: {path}")
            result.update(inventory(subdir, path + "/"))
        else:
            result[path] = cls
    return result


def check_inventory(actual, expected, label):
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        changed = sorted(k for k in actual.keys() & expected.keys()
                         if actual[k] != expected[k])
        raise RuntimeError(f"Object inventory mismatch in {label}: "
                           f"missing={missing[:5]}, extra={extra[:5]}, "
                           f"class changes={changed[:5]}")


def selection_strings(obj):
    result = []
    for item in obj:
        require(item.InheritsFrom("TObjString"),
                "Selections contains a non-TObjString item")
        result.append(str(item.GetString()))
    return tuple(result)


def read_input_list(path):
    # Match the analyzer's handling of empty lines; don't silently change URLs.
    return [line for line in Path(path).read_text().splitlines() if line]


def axis_signature(h):
    axes = (h.GetXaxis(), h.GetYaxis(), h.GetZaxis())[:h.GetDimension()]
    return tuple((ax.GetNbins(), ax.GetXmin(), ax.GetXmax(),
                  tuple(ax.GetXbins().At(i) for i in range(ax.GetXbins().GetSize())))
                 for ax in axes)


def write_replacement(f, path, obj, single_key=False):
    """Replace all old cycles of an explicitly non-additive object."""
    parent, name = path.rsplit("/", 1)
    directory = f.GetDirectory(parent)
    require(bool(directory), f"Missing output directory: {parent}")
    directory.cd()
    directory.Delete(name + ";*")
    option = ROOT.TObject.kSingleKey if single_key else 0
    require(obj.Write(name, option) > 0, f"Cannot write {path}")


def finalize(args, sources, raw, target):
    first = sources[0]
    schema = inventory(first)
    for f in sources[1:] + [raw]:
        check_inventory(inventory(f), schema, f.GetName())

    # Verify the original input lists form exactly the requested partition.
    requested = read_input_list(args.input_list)
    require(requested, "The complete input list is empty")
    require(len(requested) == len(set(requested)),
            "The complete input list contains duplicate paths")
    partition = Counter()
    for f in sources:
        path = str(get(f, "Metadata/inputFileList").GetTitle())
        part = read_input_list(path)
        require(part, f"Empty shard input list: {path}")
        partition.update(part)
    require(partition == Counter(requested),
            "Shard input lists do not form the complete, disjoint input list")

    selections = []
    efficiencies = []
    fixed_metadata = []
    additive_metadata = 0
    # Only use shard data for repairs; no serial reference is required.
    for path, cls in schema.items():
        name = path.rsplit("/", 1)[-1]
        if cls == "TList":
            require(name == "Selections", f"Unknown TList object: {path}")
            original = selection_strings(get(first, path))
            for f in sources[1:]:
                require(selection_strings(get(f, path)) == original,
                        f"Different selection lists: {path} in {f.GetName()}")
            selections.append(path)
        elif cls == "TNamed":
            require(path.startswith("Metadata/"), f"Unexpected TNamed: {path}")
            if name in PROVENANCE:
                continue
            original = str(get(first, path).GetTitle())
            for f in sources[1:]:
                require(str(get(f, path).GetTitle()) == original,
                        f"Different configuration: {path} in {f.GetName()}")
            fixed_metadata.append(path)
        elif cls.startswith("TParameter<"):
            require(path.startswith("Metadata/"), f"Unexpected parameter: {path}")
            values = [get(f, path).GetVal() for f in sources]
            if name in ADDITIVE:
                actual = get(raw, path).GetVal()
                if cls == "TParameter<double>":
                    expected = math.fsum(values)
                    same = math.isclose(actual, expected, **TOLERANCE)
                else:
                    expected = sum(int(v) for v in values)
                    same = int(actual) == expected
                require(same, f"Incorrect hadd sum for {path}: {actual} != {expected}")
                additive_metadata += 1
            elif name in CONSTANT_PARAMETERS:
                require(all(v == values[0] for v in values),
                        f"Different constant configuration: {path}")
                fixed_metadata.append(path)
            else:
                raise RuntimeError(f"Unknown parameter merging policy: {path}")
        elif cls in {"TH1D", "TH2D", "TH3D"}:
            if name.startswith("h_effic_"):
                require(EFFICIENCY.fullmatch(name) is not None,
                        f"Unrecognized efficiency name: {path}")
                efficiencies.append(path)
        else:
            raise RuntimeError(f"Unknown object type: {path} ({cls})")

    weight_axis = axis_signature(get(first, "Metadata/h_gen_weight"))
    for f in sources[1:] + [raw]:
        require(axis_signature(get(f, "Metadata/h_gen_weight")) == weight_axis,
                f"Different generator-weight binning in {f.GetName()}")

    events = int(get(raw, "Metadata/nEvents").GetVal())
    weight_counts = sum(int(get(raw, "Metadata/" + name).GetVal()) for name in
                        ("nPositiveWeights", "nNegativeWeights", "nZeroWeights"))
    require(weight_counts == events, "Generator weight counts do not sum to nEvents")

    # Restore metadata and one copy of each verified selection list.
    for path in fixed_metadata:
        write_replacement(target, path, get(first, path))
    for path in selections:
        write_replacement(target, path, get(first, path), single_key=True)
    for name, value in (("sampleName", args.sample_name),
                        ("inputFileList", args.input_list)):
        obj = ROOT.TNamed(name, str(value))
        write_replacement(target, "Metadata/" + name, obj)

    # Rebuild efficiencies from the already-merged passing/total histograms.
    for path in efficiencies:
        family, name = path.rsplit("/", 1)
        efficiency_dir = family.rsplit("/", 1)[0]
        require(efficiency_dir.endswith("/Leptons/Efficiency"),
                f"Unexpected efficiency location: {path}")
        wp, variable, channel = EFFICIENCY.fullmatch(name).groups()
        numerator = get(target, f"{family}/h_pass_{wp}_{variable}_{channel}")
        denominator = get(target, f"{efficiency_dir}/h_total_{variable}_{channel}")
        old = get(target, path)
        require(axis_signature(numerator) == axis_signature(denominator)
                == axis_signature(old), f"Efficiency axis mismatch: {path}")
        # Match the analyzer: copy the numerator, restore the efficiency labels,
        # then call ROOT's binomial Divide (including its error calculation).
        h = numerator.Clone(name + "_finalizing")
        h.SetDirectory(0)
        h.SetName(name)
        h.SetTitle(old.GetTitle())
        h.GetXaxis().SetTitle(old.GetXaxis().GetTitle())
        h.GetYaxis().SetTitle(old.GetYaxis().GetTitle())
        require(bool(h.Divide(numerator, denominator, 1.0, 1.0, "B")),
                f"Efficiency division failed: {path}")
        write_replacement(target, path, h)

    target.Flush()
    print(f"Input files:         {len(requested)}")
    print(f"Shards:              {len(sources)}")
    print(f"Events:              {events}")
    print(f"Additive parameters: {additive_metadata} validated")
    print(f"Constant metadata:   {len(fixed_metadata)} restored")
    print(f"Selection lists:     {len(selections)} restored")
    print(f"Efficiencies:        {len(efficiencies)} recalculated")
    print("Provenance:          updated")
    return schema, selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", required=True, help="Raw hadd output")
    parser.add_argument("--output", required=True, help="New finalized output")
    parser.add_argument("--sample-name", required=True, help="Complete sample name")
    parser.add_argument("--input-list", required=True, help="Complete original input list")
    parser.add_argument("shards", nargs="+", help="Original per-shard ROOT outputs")
    args = parser.parse_args()

    global ROOT
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)

    output = Path(args.output)
    require(not output.exists(), f"Output already exists: {output}")
    require(output.parent.is_dir(), f"Output directory does not exist: {output.parent}")
    paths = [Path(p).resolve() for p in args.shards]
    require(len(paths) == len(set(paths)), "Duplicate shard ROOT files")
    require(Path(args.merged).resolve() not in paths, "Raw hadd file is also a shard")
    fd, temp = tempfile.mkstemp(prefix=".finalize_", suffix=".root", dir=output.parent)
    os.close(fd)
    try:
        shutil.copyfile(args.merged, temp)
        with ExitStack() as stack:
            sources = []
            for path in paths:
                f = open_root(path)
                stack.callback(f.Close)
                sources.append(f)
            raw = open_root(args.merged)
            stack.callback(raw.Close)
            target = open_root(temp, "UPDATE")
            stack.callback(target.Close)
            schema, selections = finalize(args, sources, raw, target)
        # Reopen the result after ROOT closes it and verify the object inventory.
        check = open_root(temp)
        try:
            check_inventory(inventory(check), schema, temp)
            require(str(get(check, "Metadata/sampleName").GetTitle()) == args.sample_name,
                    "Finalized sampleName could not be verified")
            require(str(get(check, "Metadata/inputFileList").GetTitle()) == args.input_list,
                    "Finalized inputFileList could not be verified")
        finally:
            check.Close()
        # Publish only a successfully finalized file; do not overwrite an existing one.
        os.link(temp, output)
        print(f"Finalized output: {output}")
    finally:
        try:
            Path(temp).unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
