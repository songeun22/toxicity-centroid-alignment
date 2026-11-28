"""Identity base rates on the Jigsaw train file. No model is loaded.

Identity columns are filled in only when a comment was shown to identity
annotators. Rates below use that annotated subset. A missing identity value
on an unannotated comment is not treated as "not mentioned".
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.identities import ALL_GROUP_COLUMNS, GROUP_COLUMNS
from data.preprocess import resolve_csv
from tools.plots import plot_cooccurrence, plot_mention_counts, plot_toxicity_rates
from tools.runtime import run_dir


def load_annotated(csv_path):
    header = pd.read_csv(csv_path, nrows=0).columns
    missing = [column for column in ["target", *ALL_GROUP_COLUMNS] if column not in header]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    usecols = ["target", *ALL_GROUP_COLUMNS]
    has_count = "identity_annotator_count" in header
    if has_count:
        usecols.append("identity_annotator_count")
    frame = pd.read_csv(csv_path, usecols=usecols)
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    frame = frame.dropna(subset=["target"]).reset_index(drop=True)
    for column in ALL_GROUP_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if has_count:
        annotated = frame["identity_annotator_count"].fillna(0).to_numpy() > 0
    else:
        annotated = frame[ALL_GROUP_COLUMNS].notna().any(axis=1).to_numpy()
    return frame, annotated


def _row(name, mentioned, toxic):
    count = int(mentioned.sum())
    toxic_count = int((mentioned & toxic).sum())
    return {
        "name": name,
        "n": count,
        "n_toxic": toxic_count,
        "n_nontoxic": count - toxic_count,
        "toxic_rate": float(toxic_count / count) if count else 0.0,
    }


def summarize(frame, annotated, threshold):
    toxic = frame["target"].to_numpy() >= 0.5
    mentioned = frame[ALL_GROUP_COLUMNS].fillna(0).to_numpy() >= threshold
    no_identity = annotated & ~mentioned.any(axis=1)
    summary = {
        "n_rows": int(len(frame)),
        "n_annotated": int(annotated.sum()),
        "n_unannotated": int((~annotated).sum()),
        "toxic_rate_all": float(toxic.mean()),
        "toxic_rate_annotated": float(toxic[annotated].mean()) if annotated.any() else 0.0,
        "toxic_rate_no_identity": float(toxic[no_identity].mean()) if no_identity.any() else 0.0,
        "n_no_identity": int(no_identity.sum()),
        "threshold": threshold,
        "groups": {},
    }
    column_index = {name: index for index, name in enumerate(ALL_GROUP_COLUMNS)}
    panels = {}
    matrices = {}
    for family, columns in GROUP_COLUMNS.items():
        indexes = [column_index[column] for column in columns]
        family_flags = mentioned[:, indexes]
        stats = [
            _row(column, annotated & family_flags[:, index], toxic)
            for index, column in enumerate(columns)
        ]
        summary["groups"][family] = {item["name"]: item for item in stats}
        panels[family] = stats
        annotated_flags = family_flags[annotated].astype(np.float64)
        counts = annotated_flags.T @ annotated_flags
        denominator = annotated_flags.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            conditional = counts / denominator[:, None]
        conditional[~np.isfinite(conditional)] = 0.0
        matrices[family] = {"names": columns, "matrix": conditional.tolist()}
    return summary, panels, matrices


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(description="Plot identity base rates. Does not train a model.")
    parser.add_argument("--data-config", default="configs/data.json")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    data_cfg = load_json(args.data_config)
    threshold = float(data_cfg["identity_threshold"])
    csv_path = resolve_csv(data_cfg["csv_path"])
    print(f"Reading {csv_path}")
    frame, annotated = load_annotated(csv_path)
    summary, panels, matrices = summarize(frame, annotated, threshold)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = run_dir("analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"rows={summary['n_rows']:,}  annotated={summary['n_annotated']:,}"
        f"  toxic(all)={summary['toxic_rate_all']:.3%}"
        f"  toxic(no identity)={summary['toxic_rate_no_identity']:.3%}"
    )
    for family, stats in panels.items():
        ranked = sorted(stats, key=lambda item: item["toxic_rate"], reverse=True)
        top = ranked[0]
        print(
            f"  {family}: highest {top['name']} {top['toxic_rate']:.1%}"
            f" (n={top['n']:,}), lowest {ranked[-1]['name']} {ranked[-1]['toxic_rate']:.1%}"
        )

    min_n = 200
    rated = {
        family: [row for row in rows if row["n"] >= min_n]
        for family, rows in panels.items()
    }
    cooccurrence = {}
    for family, payload in matrices.items():
        keep = [row["n"] >= min_n for row in panels[family]]
        matrix = np.asarray(payload["matrix"], dtype=float)[np.ix_(keep, keep)]
        cooccurrence[family] = {
            "names": [name for name, ok in zip(payload["names"], keep) if ok],
            "matrix": matrix.tolist(),
        }
    plot_mention_counts(panels, output_dir / "mention_counts.png")
    plot_toxicity_rates(rated, summary["toxic_rate_no_identity"], output_dir / "toxicity_rates.png")
    plot_cooccurrence(cooccurrence, output_dir / "cooccurrence.png")
    print(f"Rate and co-mention plots omit identities with n < {min_n}.")
    print(f"Wrote {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
