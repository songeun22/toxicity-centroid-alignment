"""Evaluate one or more checkpoints on the shared test split."""

import argparse
import json
from pathlib import Path

from data.identities import require_group
from data.preprocess import load_splits
from eval.embedding import embed_cls, geometry_report
from eval.metrics import evaluate_predictions, jsonable, print_report
from eval.predict import predict_labels
from tools.plots import (
    plot_distance_matrix,
    plot_fairness_comparison,
    plot_method_summary,
    plot_pairwise_fpr,
    plot_subgroup_metrics,
    plot_tsne,
)
from tools.runtime import get_device, load_json, run_dir
from train.model import load_checkpoint


def _format_tas(mapping):
    if not mapping:
        return "{}"
    body = ", ".join(f"{key}={value:.3f}" for key, value in mapping.items())
    return "{" + body + "}"


def _plot_geometry(geometry, name, output_dir):
    if len(geometry["groups"]) >= 2:
        plot_distance_matrix(
            geometry["distance"],
            geometry["groups"],
            output_dir / f"{name}_distance.png",
        )
    nontoxic = geometry["nontoxic"]
    if len(nontoxic["groups"]) >= 2:
        plot_distance_matrix(
            nontoxic["distance"],
            nontoxic["groups"],
            output_dir / f"{name}_distance_nontoxic.png",
        )


def threshold_identities(frame, group, threshold):
    """0/1 identity columns, so geometry uses the rows the metrics use."""
    columns = require_group(group)
    frame = frame.copy()
    frame[columns] = (frame[columns] >= threshold).astype(float)
    return frame


def parse_checkpoint(item, group):
    """name=path, with {group} in path filled from --group."""
    if "=" not in item:
        raise ValueError(f"Expected name=path, got {item!r}.")
    name, path = item.split("=", 1)
    if not name or not path:
        raise ValueError(f"Expected name=path, got {item!r}.")
    return name, path.format(group=group)


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoints on the held-out test split.")
    parser.add_argument("--data-config", default="configs/data.json")
    parser.add_argument("--group", required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help=(
            "Repeatable name=path. {group} in path is filled from --group. "
            "The name is used in the table and in output files."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Also write TAS, the pairwise distance matrix, and a t-SNE of the CLS embeddings.",
    )
    parser.add_argument("--embedding-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    require_group(args.group)

    data_cfg = load_json(args.data_config)
    device = get_device()
    _train, _valid, test_frame = load_splits(data_cfg)
    print(f"Evaluating on the held-out test split, n={len(test_frame)}, group={args.group}.")

    output_dir = Path(args.output_dir or run_dir("eval", args.group))
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(data_cfg["identity_threshold"])
    reports = {}

    for item in args.checkpoint:
        name, path = parse_checkpoint(item, args.group)
        model, tokenizer, meta = load_checkpoint(path, device)
        max_length = int(meta.get("max_length", data_cfg["max_length"]))
        predictions = predict_labels(
            model, test_frame, tokenizer, max_length, args.batch_size, device
        )
        report = evaluate_predictions(
            test_frame,
            predictions,
            args.group,
            threshold,
            int(data_cfg["fairness_min_count"]),
        )
        report["checkpoint"] = path
        report["meta"] = meta
        reports[name] = report
        print_report(name, report)
        (output_dir / f"{name}.json").write_text(json.dumps(jsonable(report), indent=2))
        print(f"Wrote {output_dir / f'{name}.json'}")

        if args.embeddings:
            embeddings, embedded = embed_cls(
                model,
                test_frame,
                tokenizer,
                max_length,
                args.batch_size,
                device,
                max_samples=args.embedding_samples,
                seed=int(data_cfg["seed"]),
            )
            embedded = threshold_identities(embedded, args.group, threshold)
            geometry = geometry_report(embeddings, embedded, args.group)
            (output_dir / f"{name}_geometry.json").write_text(json.dumps(geometry, indent=2))
            _plot_geometry(geometry, name, output_dir)
            plot_tsne(
                embeddings,
                embedded["toxicity"].to_numpy(),
                output_dir / f"{name}_tsne.png",
                seed=int(data_cfg["seed"]),
            )
            print(
                f"  v_tox norm={geometry['v_tox_norm']:.4f}"
                f"  TAS={_format_tas(geometry['tas'])}"
                f"  TAS_nontoxic={_format_tas(geometry['nontoxic']['tas'])}"
            )

    names = list(reports)
    if len(names) >= 2:
        plot_subgroup_metrics(reports, args.group, output_dir / "subgroup_metrics.png")
        plot_fairness_comparison(reports, args.group, output_dir / "fairness.png")
        plot_pairwise_fpr(reports, args.group, output_dir / "fpr_pairwise.png")
        plot_method_summary(reports, output_dir / "method_summary.png")
        print(f"Wrote comparison plots under {output_dir}")


if __name__ == "__main__":
    main()
