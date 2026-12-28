"""Regenerate the December population-size and heterogeneity figures offline."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reproduced_figures"
PLOTS = {
    "3": ("--output", "figure3_current/reproduce.py"),
    "4": ("--out", "figure4_current/reproduce_figure4.py"),
    "S8": ("script", "population_size/plot_grouping_robustness.py"),
    "S9": ("script", "population_size/plot_city_size.py"),
    "S10-S11": ("script", "population_size/plot_s10_vacancies_and_rules.py"),
    "S12": ("script", "personality/plot_description_strength.py"),
    "S13": ("script", "personality/plot_questionnaire_summary.py"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", nargs="*", help="Select 3, 4, S8, S9, S10-S11, S12, or S13. Default: all.")
    parser.add_argument("--data-only", action="store_true", help="Rebuild only Figure 3 and 4 CSVs without plotting dependencies.")
    parser.add_argument("--from-archive", action="store_true", help="Verify Figures 3 and 4 against the original run records.")
    args = parser.parse_args()
    selected = args.figure or (["3", "4"] if args.data_only or args.from_archive else PLOTS)
    if args.data_only and set(selected) - {"3","4"}:
        parser.error("--data-only supports Figures 3 and 4.")
    if any(key not in PLOTS for key in selected):
        parser.error("Choose from " + ", ".join(PLOTS))
    os.environ.setdefault("MPLBACKEND", "Agg")
    OUTPUT.mkdir(exist_ok=True)
    for key in selected:
        mode, target = PLOTS[key]
        cmd = [sys.executable, str(ROOT / "analysis" / target)]
        if mode != "script":
            cmd.extend([mode, str(OUTPUT)])
            if args.data_only:
                cmd.append("--data-only")
            if args.from_archive:
                cmd.append("--verify-raw" if key == "3" else "--from-archive")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
