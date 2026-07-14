"""
plot_core_block_existence.py — Read scrape.py's output (scraped_data_core.json)
and plot how many pages exist vs. don't, per core block (coi /
legal-assistance / sogi).

This is a pure post-processing step: it does NOT hit the network at all.
scrape.py already did the work of fetching each URL and determining `exists`
(via the placeholder-text check — see scrape.py's PLACEHOLDER_TEXT /
is_placeholder_page()), and wrote one record per URL to scraped_data_core.json
with "section" and "exists" fields already on it. This script just reads
that file, tallies counts by section, and renders the chart.

Input:
    scraped_data_core.json — produced by running scrape.py first.
    Each record is expected to have at least:
        {"url": ..., "section": "coi" | "legal-assistance" | "sogi" | None,
         "exists": true/false, ...}
    Records with section=None (pages outside the 3 core blocks) are ignored
    here — they shouldn't be present at all if scrape.py was run with
    CORE_BLOCKS_ONLY=True, but are skipped defensively in case it wasn't.

Output:
    core_block_existence.png — grouped bar chart (exists vs. missing per section)

Usage:
    python3 scrape.py                        # produces scraped_data_core.json
    python3 plot_core_block_existence.py      # reads it, makes the plot
    python3 plot_core_block_existence.py --input /path/to/other_file.json
"""

import argparse
import json
import sys
import matplotlib.pyplot as plt

DEFAULT_INPUT = "scraped_data_core.json"
OUTPUT_PLOT = "core_block_existence.png"

# Display order + friendly names for the plot. Keys must match the
# `section` values written by scrape.py's get_section().
SECTION_DISPLAY = [
    ("coi", "Country of Origin\nInformation (COI)"),
    ("legal-assistance", "Legal Assistance\nby Country"),
    ("sogi", "SOGI Country\nList"),
]
VALID_SECTIONS = {section for section, _ in SECTION_DISPLAY}


def load_records(path: str) -> list[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
    except FileNotFoundError:
        sys.exit(
            f"Error: '{path}' not found. Run scrape.py first to produce it, "
            f"or pass --input /path/to/file.json."
        )
    except json.JSONDecodeError as e:
        sys.exit(f"Error: '{path}' is not valid JSON ({e}).")

    if not isinstance(records, list):
        sys.exit(f"Error: expected '{path}' to contain a JSON list of records.")
    return records


def tally_by_section(records: list[dict]) -> dict[str, dict[str, int]]:
    """Return {section: {"exists": N, "missing": M}} for each of the 3 sections.
    Records with a section outside the 3 core blocks (None, or anything not
    in VALID_SECTIONS — e.g. special-issues, our-team) are skipped, since
    they're out of scope for this chart."""
    tally = {section: {"exists": 0, "missing": 0} for section, _ in SECTION_DISPLAY}

    skipped = 0
    missing_fields = 0
    for record in records:
        section = record.get("section")
        if section not in VALID_SECTIONS:
            skipped += 1
            continue
        if "exists" not in record:
            missing_fields += 1
            continue
        key = "exists" if record["exists"] else "missing"
        tally[section][key] += 1

    if skipped:
        print(f"Skipped {skipped} record(s) outside the 3 core blocks.")
    if missing_fields:
        print(
            f"Skipped {missing_fields} record(s) missing an 'exists' field "
            f"(was this file produced by an older version of scrape.py?)."
        )

    return tally


def plot_tally(tally: dict[str, dict[str, int]]) -> None:
    sections = [section for section, _ in SECTION_DISPLAY]
    display_names = [name for _, name in SECTION_DISPLAY]

    exists_counts = [tally[s]["exists"] for s in sections]
    missing_counts = [tally[s]["missing"] for s in sections]
    totals = [e + m for e, m in zip(exists_counts, missing_counts)]

    if sum(totals) == 0:
        sys.exit(
            "Error: no matching records found for coi / legal-assistance / sogi. "
            "Check that the input file has 'section' and 'exists' fields set."
        )

    x = range(len(sections))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    bars_exist = ax.bar(
        [i - width / 2 for i in x], exists_counts, width,
        label="Exists", color="#2e7d32",
    )
    bars_missing = ax.bar(
        [i + width / 2 for i in x], missing_counts, width,
        label="Does not exist (placeholder)", color="#c62828",
    )

    ax.set_ylabel("Number of pages")
    ax.set_title("Page existence by core block — Rights in Exile")
    ax.set_xticks(list(x))
    ax.set_xticklabels(display_names)
    ax.legend()
    ax.bar_label(bars_exist, padding=3)
    ax.bar_label(bars_missing, padding=3)

    max_count = max(totals) if max(totals) > 0 else 1
    for i, total in enumerate(totals):
        ax.text(
            i, max(exists_counts[i], missing_counts[i]) + max_count * 0.06,
            f"n={total}", ha="center", fontsize=9, color="gray",
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=150)
    print(f"Saved plot -> {OUTPUT_PLOT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default=DEFAULT_INPUT,
        help=f"Path to scrape.py's output JSON (default: {DEFAULT_INPUT})",
    )
    args = parser.parse_args()

    records = load_records(args.input)
    print(f"Loaded {len(records)} records from {args.input}.")

    tally = tally_by_section(records)

    print("\nSummary:")
    for section, label in SECTION_DISPLAY:
        counts = tally[section]
        total = counts["exists"] + counts["missing"]
        print(f"  {label.replace(chr(10), ' ')}: {counts['exists']} exist / {counts['missing']} missing (of {total})")

    plot_tally(tally)


if __name__ == "__main__":
    main()