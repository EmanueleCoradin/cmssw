#!/usr/bin/env python3

import argparse
import re
from pathlib import Path


# Map the primary dataset names to the campaign names.
DATASET_MAP = {
    "DYto2L-2Jets_MLL-50": "DYto2L2Jets",
    "DYto2Tau_MLL-50": "DYto2Tau",
}

STATUS_HEADER = "FORESTING STATUS"


def read_status_report(path):
    statuses = {}

    pattern = re.compile(
        r"^(\S+)\s+"
        r"(\d+)\s+"         # Total
        r"(\d+)\s+"         # Finished
        r"(\d+)\s+"         # Failed
        r"(\d+)\s+"         # Active
        r"(\d+)\s+"         # Unsubmitted
        r"(\d+)\s+"         # Unknown
        r"([\d.]+)%\s+"     # Completion
        r"(.+)$"            # Status
    )

    for line in path.read_text().splitlines():
        match = pattern.match(line.strip())

        if not match:
            continue

        sample, total, finished, failed, active, \
            unsubmitted, unknown, fraction, status = match.groups()

        statuses[sample] = {
            "total": int(total),
            "finished": int(finished),
            "failed": int(failed),
            "active": int(active),
            "unsubmitted": int(unsubmitted),
            "unknown": int(unknown),
            "fraction": float(fraction),
            "status": status.strip(),
        }

    if not statuses:
        raise RuntimeError("No valid dataset entries in status report")

    return statuses


def extract_sample(dataset_cell):
    # Extract the primary dataset from the Markdown DAS link.
    match = re.search(r"\[/([^/]+)/", dataset_cell)

    if not match:
        return None

    # Distinguish the embedded TT sample from the NoPU sample.
    if "MiniAOD-NoPU" in dataset_cell:
        return None

    primary = match.group(1).split("_TuneCP5")[0]

    return DATASET_MAP.get(primary, primary)


def format_status(info):
    status = info["status"]
    total = info["total"]
    finished = info["finished"]
    failed = info["failed"]
    active = info["active"]
    unsubmitted = info["unsubmitted"]
    unknown = info["unknown"]
    fraction = info["fraction"]

    if status == "COMPLETED" and total > 0:
        return f"Completed ({finished}/{total})"

    if status == "NOT SUBMITTED":
        return "Not submitted"

    label = {
        "PROCESSING": "Processing",
        "FAILURES": "Failures",
        "PARTIALLY SUBMITTED": "Partially submitted",
        "UNKNOWN": "Unknown",
    }.get(status, status)

    details = [
        f"{fraction:.1f}%",
        f"{finished}/{total} finished",
    ]

    if failed:
        details.append(f"{failed} failed")

    if active:
        details.append(f"{active} active")

    if unsubmitted:
        details.append(f"{unsubmitted} unsubmitted")

    if unknown:
        details.append(f"{unknown} unknown")

    return f"{label} — " + ", ".join(details)


def update_table(table_path, statuses):
    output = []
    status_index = None
    matched = set()

    for line in table_path.read_text().splitlines():

        if not line.strip().startswith("|"):
            output.append(line)
            continue

        cells = [
            cell.strip()
            for cell in line.strip().strip("|").split("|")
        ]

        if "DATASET" in cells:
            if STATUS_HEADER not in cells:
                cells.append(STATUS_HEADER)

            status_index = cells.index(STATUS_HEADER)

        elif status_index is not None:

            while len(cells) <= status_index:
                cells.append("")

            # Markdown header separator.
            if all(re.fullmatch(r":?-+:?", c) for c in cells[:2]):
                cells[status_index] = "---"

            elif len(cells) > 1 and cells[1]:
                sample = extract_sample(cells[1])

                if sample in statuses:
                    cells[status_index] = format_status(
                        statuses[sample]
                    )
                    matched.add(sample)
                else:
                    # No status information in the report.
                    cells[status_index] = "Not monitored"

        output.append("| " + " | ".join(cells) + " |")

    if status_index is None:
        raise RuntimeError("Dataset table header not found")

    unmatched = set(statuses) - matched

    if unmatched:
        print("WARNING: unmatched report entries:")
        for sample in sorted(unmatched):
            print("  ", sample)

    return "\n".join(output) + "\n"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("table", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("-o", "--output", type=Path)

    args = parser.parse_args()

    statuses = read_status_report(args.report)
    updated = update_table(args.table, statuses)

    output = args.output or args.table

    # Write atomically to protect the original table.
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(updated)
    temporary.replace(output)

    print(f"Updated table: {output}")


if __name__ == "__main__":
    main()
