"""Methods side by side across identity families, from eval JSON.

Reads <eval-dir>/<family>/<method>.json written by eval.evaluate.
"""

import argparse
import json
from pathlib import Path

from tools.plots import plot_family_comparison
from tools.runtime import run_dir


def load_reports(eval_dir, families, methods):
    reports = {}
    for family in families:
        reports[family] = {}
        for method in methods:
            path = eval_dir / family / f"{method}.json"
            reports[family][method] = json.loads(path.read_text())
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    eval_dir = Path(run_dir("eval"))
    reports = load_reports(eval_dir, args.families, args.methods)
    plot_family_comparison(reports, eval_dir / "families.png")


if __name__ == "__main__":
    main()
