#!/usr/bin/env python3
"""Export full and automatically zoomed PNGs from PbPb23 Zee stack canvases.

Run inside the CMSSW environment (PyROOT is required). No event input is read,
and the original stack ROOT files are opened read-only.
"""

import argparse
from array import array
from bisect import bisect_left, bisect_right
from itertools import islice
import math
from pathlib import Path


STACKS = ("stack_raw.root", "stack_yield_matched.root", "stack_rhoVzWeighted.root")
# Keep in sync with dyColor in stack/h_stack_Zll.C (CMS palette).
DY_COLOR = "#e42536"


def occupied_range(values, errors, trim_fraction):
    """Return inclusive 1-based bin range, or None for an empty histogram.

    Without trimming, nonzero uncertainties count as occupied (important for
    signed MC weights). With trimming, discard at most half the specified
    absolute-content fraction per tail; still retain uncertainty-only bins
    when the total absolute content is zero.
    """
    if not all(math.isfinite(x) for x in (*values, *errors)):
        raise ValueError("Non-finite histogram bin content or error")
    occupied = [i for i, (v, e) in enumerate(zip(values, errors), 1) if v != 0 or e != 0]
    if not occupied:
        return None
    weights = [abs(v) for v in values]
    total = math.fsum(weights)
    if trim_fraction == 0 or total == 0:
        return occupied[0], occupied[-1]
    budget = total * trim_fraction / 2
    first, last = 1, len(weights)
    cumulative = 0.0
    while first < last and cumulative + weights[first - 1] <= budget:
        cumulative += weights[first - 1]
        first += 1
    cumulative = 0.0
    while last > first and cumulative + weights[last - 1] <= budget:
        cumulative += weights[last - 1]
        last -= 1
    return first, last


def merge_range(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), max(a[1], b[1])


def log_y_support(canvas):
    """Positive bin centers and upper error endpoints for log-y displays."""
    _, _, _, data, mc, _ = components(canvas)
    positive = []
    high = []
    negative = 0
    for hist in (data, mc):
        for value, error in zip(*hist_values(hist)):
            if not (math.isfinite(value) and math.isfinite(error)):
                raise ValueError("Non-finite histogram bin content or error")
            if value > 0:
                positive.append(value)
            elif value < 0:
                negative += 1
            if value + error > 0:
                high.append(value + error)
    if negative:
        print(f"WARNING: {canvas.GetName()}: {negative} negative bins cannot "
              "be displayed on a log-y axis", flush=True)
    return (min(positive) if positive else math.inf,
            max(high) if high else 0.0)


def log_y_limits(support):
    low, high = support
    if not math.isfinite(low) or not high > 0:
        raise RuntimeError("Cannot display a histogram with no positive bins on log-y")
    ymin = 0.5 * low
    # Reserve 40% of the logarithmic height for selections and legend.
    log_min = math.log10(ymin)
    log_high = math.log10(max(high, 10 * ymin))
    ymax = 10 ** (log_min + (log_high - log_min) / 0.6)
    return ymin, ymax


def selected_canvas_keys(ROOT, directory, prefix):
    for path, key in canvas_keys(ROOT, directory):
        if prefix is None or path.parts[:len(prefix.parts)] == prefix.parts:
            yield path, key


def explicit_x_bins(edges, xmin, xmax):
    """Cover the requested interval with whole original bins, no extra padding."""
    if not (math.isfinite(xmin) and math.isfinite(xmax)
            and edges[0] <= xmin < xmax <= edges[-1]):
        raise ValueError(f"Invalid x interval [{xmin}, {xmax}] for [{edges[0]}, {edges[-1]}]")
    return bisect_right(edges, xmin), bisect_left(edges, xmax)


def ratio_limits(extents):
    """Use every visible finite ratio point and uncertainty-band endpoint."""
    if not extents:
        return None
    lo = min(0.9, min(x[0] for x in extents))
    hi = max(1.1, max(x[1] for x in extents))
    pad = 0.08 * (hi - lo)
    return (max(0.0, lo - pad) if lo >= 0 else lo - pad, hi + pad)


def keys(directory):
    """Return the latest cycle of each key, once."""
    names = sorted({str(k.GetName()) for k in directory.GetListOfKeys()})
    return (directory.GetKey(name) for name in names)


def canvas_keys(ROOT, directory, prefix=Path()):
    for key in keys(directory):
        name = str(key.GetName())
        cls = ROOT.TClass.GetClass(key.GetClassName())
        if not cls:
            continue
        path = prefix / name
        if cls.InheritsFrom(ROOT.TDirectory.Class()):
            yield from canvas_keys(ROOT, directory.GetDirectory(name), path)
        elif cls.InheritsFrom(ROOT.TCanvas.Class()):
            yield path, key


def components(canvas):
    upper = canvas.GetPrimitive("upper")
    lower = canvas.GetPrimitive("lower")
    if not upper or not lower:
        raise RuntimeError(f"Missing stack pads in {canvas.GetName()}")
    stack = upper.GetPrimitive("stack")
    data = upper.GetPrimitive(canvas.GetName())
    frame = lower.GetPrimitive("ratioFrame")
    if not stack or not data or not frame or not data.InheritsFrom("TH1"):
        raise RuntimeError(f"Unexpected stack canvas structure: {canvas.GetName()}")
    mc = list(stack.GetHists())
    if len(mc) != 1:
        raise RuntimeError("Expected the current single-DY stack implementation")
    return upper, lower, stack, data, mc[0], frame


def restore_dy_color(ROOT, canvas):
    """Repair legacy canvases whose custom TColor was not serialized."""
    upper, _, stack, _, mc, _ = components(canvas)
    color = ROOT.TColor.GetColor(DY_COLOR)
    # THStack paints its cumulative clone, not necessarily the input histogram.
    # Do not call stack.Modified(): it also discards the styled drawing frame.
    for hist in (mc, *list(stack.GetStack())):
        hist.SetFillColor(color)
        hist.SetFillStyle(1001)
        hist.SetLineColor(color)
    for obj in upper.GetListOfPrimitives():
        if obj.InheritsFrom("TLegend"):
            for entry in obj.GetListOfPrimitives():
                if str(entry.GetLabel()).startswith("DY"):
                    entry.SetObject(mc)
                    entry.SetFillColor(color)
                    entry.SetFillStyle(1001)
                    entry.SetLineColor(color)
    upper.Modified()
    canvas.Modified()


def bin_edges(hist):
    axis = hist.GetXaxis()
    return tuple(axis.GetBinLowEdge(i) for i in range(1, hist.GetNbinsX() + 2))


def hist_values(hist):
    n = hist.GetNbinsX()
    return ([hist.GetBinContent(i) for i in range(1, n + 1)],
            [hist.GetBinError(i) for i in range(1, n + 1)])


def inspect(canvas, trim_fraction):
    _, _, _, data, mc, frame = components(canvas)
    edges = bin_edges(data)
    if edges != bin_edges(mc) or edges != bin_edges(frame):
        raise RuntimeError("Inconsistent histogram binning within canvas")
    if any(data.GetXaxis().GetBinLabel(i) for i in range(1, data.GetNbinsX() + 1)):
        return edges, (1, data.GetNbinsX())  # preserve categorical axes
    bounds = None
    for hist in (data, mc):
        bounds = merge_range(bounds, occupied_range(*hist_values(hist), trim_fraction))
    return edges, bounds


def export(canvas, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.Modified()
    canvas.Update()
    canvas.Print(str(path), "png")
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"PNG export failed: {path}")


def make_pad(ROOT, source, canvas):
    """Recreate the source pad's geometry and style without its stale frame."""
    canvas.cd()
    pad = ROOT.TPad(source.GetName(), "", source.GetXlowNDC(), source.GetYlowNDC(),
                    source.GetXlowNDC() + source.GetWNDC(),
                    source.GetYlowNDC() + source.GetHNDC())
    for attr in ("LeftMargin", "RightMargin", "TopMargin", "BottomMargin",
                 "Tickx", "Ticky", "Gridx", "Gridy", "FillColor", "FillStyle",
                 "FrameFillColor", "FrameFillStyle", "FrameLineColor",
                 "FrameLineStyle", "FrameLineWidth", "BorderMode", "BorderSize"):
        getattr(pad, "Set" + attr)(getattr(source, "Get" + attr)())
    pad.Draw()
    # The caller keeps this proxy alive until the canvas has been printed.
    return pad


def draw_frame(ROOT, pad, template, edges, first, last, ymin, ymax, name):
    """Draw a fresh histogram frame with the requested physical bin edges.

    Do not use SetRangeUser on the streamed THStack: its cached drawing
    histogram can be rebuilt on repaint in ROOT 6.26. The new frame's actual
    bin limits are the desired zoom limits, independent of any range bits.
    """
    pad.cd()
    frame = ROOT.TH1D(name, "", last - first + 1,
                      array("d", edges[first - 1:last + 1]))
    frame.SetDirectory(0)
    frame.SetStats(False)
    for target, source in ((frame.GetXaxis(), template.GetXaxis()),
                           (frame.GetYaxis(), template.GetYaxis())):
        target.ImportAttributes(source)
        target.SetTitle(source.GetTitle())
    # Preserve categorical labels when present (inspect uses their full range).
    for i in range(first, last + 1):
        label = template.GetXaxis().GetBinLabel(i)
        if label:
            frame.GetXaxis().SetBinLabel(i - first + 1, label)
    frame.SetMinimum(ymin)
    frame.SetMaximum(ymax)
    frame.Draw("AXIS")
    return frame


def validate_axes(canvas, pads, xmin, xmax):
    """Reject an export if either repainted pad has the wrong x limits."""
    for pad in pads:
        if not (math.isclose(pad.GetUxmin(), xmin, rel_tol=1e-8, abs_tol=1e-8)
                and math.isclose(pad.GetUxmax(), xmax, rel_tol=1e-8, abs_tol=1e-8)):
            raise RuntimeError(f"X-axis update failed for {canvas.GetName()}/{pad.GetName()}: "
                               f"expected [{xmin}, {xmax}], got [{pad.GetUxmin()}, {pad.GetUxmax()}]")


def zoom(ROOT, canvas, edges, bounds, padding, path, log_limits=None):
    upper, lower, stack, data, mc, frame = components(canvas)
    n = data.GetNbinsX()
    first, last = bounds if bounds is not None else (1, n)
    first, last = max(1, first - padding), min(n, last + padding)
    xmin, xmax = edges[first - 1], edges[last]

    # Use the original upper y range, including the annotation headroom.
    # GetHistogram is used only as a style template, never as the new frame.
    canvas.Update()
    upper_template = stack.GetHistogram()
    if not upper_template:
        raise RuntimeError("Missing THStack drawing histogram")
    extents = []
    for name in ("dataMCRatio", "mcRatioStatBand"):
        graph = lower.GetPrimitive(name)
        if not graph:
            continue
        for i in range(graph.GetN()):
            x, y = graph.GetPointX(i), graph.GetPointY(i)
            err = graph.GetErrorY(i)
            if xmin <= x < xmax and all(math.isfinite(v) for v in (x, y, err)):
                extents.append((y - err, y + err))
    limits = ratio_limits(extents)
    if limits is None:
        limits = lower.GetUymin(), lower.GetUymax()

    result = ROOT.TCanvas(str(canvas.GetName()) + "_zoom", "",
                          canvas.GetWw(), canvas.GetWh())
    result.SetCanvasSize(canvas.GetWw(), canvas.GetWh())
    # Hold the pads and explicit frames until export and canvas cleanup.
    keep = []
    try:
        top = make_pad(ROOT, upper, result)
        bottom = make_pad(ROOT, lower, result)
        keep.extend((top, bottom))
        if log_limits is not None:
            top.SetLogy(True)
        ymin, ymax = log_limits if log_limits is not None else (upper.GetUymin(), upper.GetUymax())
        top_frame = draw_frame(ROOT, top, upper_template, edges, first, last,
                               ymin, ymax, "zoomUpperFrame")
        keep.append(top_frame)
        top_frame.GetXaxis().SetTitle("")
        top_frame.GetXaxis().SetLabelSize(0.0)

        # The checked-in stack has exactly one DY component; draw its histogram
        # directly on the explicit frame, preserving style and signed contents.
        # DrawCopy/DrawClone avoid sharing pad-owned primitives between canvases.
        mc.DrawCopy("HIST SAME")
        band = upper.GetPrimitive("mcStatBand")
        if band and band.GetN():
            band.DrawClone("2 SAME")
        data.DrawCopy("E1 SAME")
        for obj in upper.GetListOfPrimitives():
            if obj.InheritsFrom("TLegend") or obj.InheritsFrom("TLatex"):
                obj.DrawClone()
        top.RedrawAxis()

        bottom_frame = draw_frame(ROOT, bottom, frame, edges, first, last,
                                  *limits, "zoomRatioFrame")
        keep.append(bottom_frame)
        band = lower.GetPrimitive("mcRatioStatBand")
        if band and band.GetN():
            band.DrawClone("2 SAME")
        for obj in lower.GetListOfPrimitives():
            if obj.InheritsFrom("TLine") and obj.GetY1() == 1 and obj.GetY2() == 1:
                line = obj.DrawClone("SAME")
                line.SetX1(xmin)
                line.SetX2(xmax)
        points = lower.GetPrimitive("dataMCRatio")
        if points and points.GetN():
            points.DrawClone("P SAME")
        bottom.RedrawAxis()

        result.cd()
        top.Modified()
        bottom.Modified()
        result.Modified()
        result.Update()
        validate_axes(result, (top, bottom), xmin, xmax)
        # Revalidate after printing as well, so a repaint cannot silently
        # restore the original x range.
        export(result, path)
        try:
            validate_axes(result, (top, bottom), xmin, xmax)
            validate_log_y(top, bottom, log_limits)
        except RuntimeError:
            path.unlink()
            raise
    finally:
        result.Close()


def validate_log_y(upper, lower, limits):
    if limits is None:
        return
    if not upper.GetLogy() or lower.GetLogy():
        raise RuntimeError("Expected logarithmic upper pad and linear ratio pad")
    expected = tuple(math.log10(v) for v in limits)
    actual = (upper.GetUymin(), upper.GetUymax())
    if not all(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)
               for a, b in zip(actual, expected)):
        raise RuntimeError(f"Log-y range update failed: expected {expected}, got {actual}")


def open_stack(ROOT, path):
    f = ROOT.TFile.Open(str(path), "READ")
    if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered):
        raise RuntimeError(f"Cannot open intact stack file: {path}")
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Completed production_runs/PbPb23_Zee_MassSelection.* directory")
    parser.add_argument("--output-dir", type=Path, help="New output directory (default: RUN_DIR/stack_png)")
    parser.add_argument("--padding-bins", type=int, default=1, help="Extra bins on each side of the occupied range (default: 1)")
    parser.add_argument("--trim-fraction", type=float, default=0.0,
                        help="Optional total absolute-bin-content tail fraction per histogram (default: 0, no occupied-bin trimming)")
    parser.add_argument("--max-canvases", type=int,
                        help="Process at most this many canvases per stack file (smoke test)")
    parser.add_argument("--path-prefix", type=Path,
                        help="Export only canvases under this ROOT directory")
    parser.add_argument("--log-y", nargs="+", default=[], metavar="HIST",
                        help="Histogram names to display with log-y on the upper pad only")
    parser.add_argument("--x-range", nargs=3, action="append", default=[],
                        metavar=("HIST", "MIN", "MAX"),
                        help="Override zoom x limits for a histogram name; snap outward to bin edges (repeatable)")
    args = parser.parse_args()
    x_overrides = {}
    for hist, xmin, xmax in args.x_range:
        try:
            lo, hi = float(xmin), float(xmax)
            if hist in x_overrides or not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError
        except ValueError:
            parser.error(f"Invalid or duplicate --x-range for {hist}: {xmin} {xmax}")
        x_overrides[hist] = lo, hi
    if args.max_canvases is not None and args.max_canvases <= 0:
        parser.error("--max-canvases must be positive")
    if args.padding_bins < 0 or not 0 <= args.trim_fraction < 1:
        parser.error("Require --padding-bins >= 0 and 0 <= --trim-fraction < 1")

    run_dir = args.run_dir.resolve(strict=True)
    for name in STACKS:
        if not (run_dir / name).is_file():
            parser.error(f"Missing {run_dir / name}; select a completed production run")
    destination = args.output_dir.resolve() if args.output_dir else run_dir / "stack_png"
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}; choose a new --output-dir")

    import ROOT
    ROOT.gROOT.SetBatch(True)

    # First pass: obtain a common x window for each histogram path across all
    # three comparisons (even where the MC support changes after weighting).
    ranges = {}
    log_support = {}
    counts = {}
    for name in STACKS:
        print(f"Inspecting {name}", flush=True)
        f = open_stack(ROOT, run_dir / name)
        count = 0
        try:
            for path, key in islice(selected_canvas_keys(ROOT, f, args.path_prefix), args.max_canvases):
                canvas = key.ReadObj()
                try:
                    edges, bounds = inspect(canvas, args.trim_fraction)
                    if path in ranges:
                        old_edges, old_bounds = ranges[path]
                        if old_edges != edges:
                            raise RuntimeError(f"Binning differs between stack files: {path}")
                        bounds = merge_range(old_bounds, bounds)
                    ranges[path] = edges, bounds
                    if path.name in args.log_y:
                        lo, hi = log_y_support(canvas)
                        old_lo, old_hi = log_support.get(path, (math.inf, 0.0))
                        log_support[path] = min(lo, old_lo), max(hi, old_hi)
                    count += 1
                finally:
                    canvas.Close()
                    del canvas
        finally:
            f.Close()
        if count == 0:
            raise RuntimeError(f"No stack canvases found in {name}")
        counts[name] = count

    missing = set(args.log_y) - {path.name for path in log_support}
    if missing:
        parser.error(f"Requested log-y histograms not found: {', '.join(sorted(missing))}")
    log_ranges = {path: log_y_limits(support)
                  for path, support in log_support.items()}
    missing = set(x_overrides) - {path.name for path in ranges}
    if missing:
        parser.error(f"Requested x-range histograms not found: {', '.join(sorted(missing))}")
    explicit_bounds = {}
    for path, (edges, _) in ranges.items():
        if path.name in x_overrides:
            try:
                first, last = explicit_x_bins(edges, *x_overrides[path.name])
            except ValueError as exc:
                parser.error(f"{path}: {exc}")
            explicit_bounds[path] = first, last
            print(f"Explicit zoom {path}: [{edges[first - 1]}, {edges[last]}]", flush=True)

    destination.mkdir(parents=True, exist_ok=False)
    # Second pass: write the full view first; then adjust only the in-memory
    # canvas and write the zoomed view. The input file is never written.
    for name in STACKS:
        print(f"Exporting {counts[name]} canvases from {name}", flush=True)
        f = open_stack(ROOT, run_dir / name)
        written = 0
        try:
            for path, key in islice(selected_canvas_keys(ROOT, f, args.path_prefix), args.max_canvases):
                canvas = key.ReadObj()
                try:
                    restore_dy_color(ROOT, canvas)
                    relative = Path(name).stem / path.parent / (path.name + ".png")
                    limits = log_ranges.get(path)
                    full_path = destination / "full" / relative
                    if limits is None:
                        export(canvas, full_path)
                    else:
                        # ROOT's THStack painter adds its own log-y margins
                        # even for explicit bounds. Use the independent frame
                        # for the full view as well as for the zoomed view.
                        edges, _ = ranges[path]
                        zoom(ROOT, canvas, edges, (1, len(edges) - 1), 0,
                             full_path, log_limits=limits)
                    edges, bounds = ranges[path]
                    padding = args.padding_bins
                    if path in explicit_bounds:
                        bounds, padding = explicit_bounds[path], 0
                    zoom(ROOT, canvas, edges, bounds, padding,
                         destination / "zoom" / relative, log_limits=limits)
                    written += 1
                finally:
                    canvas.Close()
                    del canvas
        finally:
            f.Close()
        if written != counts[name]:
            raise RuntimeError(f"Canvas count changed in {name}")
        print(f"Finished {name}: {written} full + {written} zoomed PNGs", flush=True)
    print(f"PNG export completed: {destination}", flush=True)


if __name__ == "__main__":
    main()
