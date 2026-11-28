"""CLS geometry of pretrained BERT, before any toxicity finetuning.

Reads the train split only. One toxicity t-SNE, and for each identity
family a group-colored t-SNE plus the non-toxic pairwise distance.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import BertTokenizer

from data.identities import ALL_GROUP_COLUMNS, GROUP_COLUMNS
from data.preprocess import load_splits
from eval.embedding import embed_cls, geometry_report
from tools.plots import (
    plot_centroid_plane,
    plot_distance_matrix,
    plot_tsne,
    plot_tsne_groups,
)
from tools.runtime import get_device, load_json, run_dir
from train.centroids import sample_class_rows
from train.model import ToxicityClassifier

# Per (identity column, toxicity label), plus this many identity-free rows.
# Sized so one forward pass fits an 8GB GPU before any finetuning.
PER_GROUP = 200
EMBED_BATCH = 32


def primary_names(frame, columns):
    weights = frame[columns].to_numpy()
    names = np.array(columns, dtype=object)[weights.argmax(axis=1)]
    names = names.copy()
    names[weights.max(axis=1) <= 0] = "no_identity"
    return names


def with_background(frame, subset, count, seed):
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(frame["any_identity"].to_numpy() == 0)
    if len(pool) > count:
        pool = rng.choice(pool, size=count, replace=False)
    extra = frame.iloc[np.asarray(pool)]
    return pd.concat([subset, extra], ignore_index=True)


def family_slice(embeddings, frame, columns):
    mentioned = frame[columns].to_numpy().sum(axis=1) > 0
    background = frame["any_identity"].to_numpy() == 0
    index = np.flatnonzero(mentioned | background)
    return embeddings[index], frame.iloc[index].reset_index(drop=True)


def _mean_spread(distance):
    matrix = np.asarray(distance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return None
    index = np.triu_indices(matrix.shape[0], k=1)
    return float(matrix[index].mean())


def main():
    parser = argparse.ArgumentParser(
        description="Pretrained CLS geometry. Does not train."
    )
    parser.add_argument("--data-config", default="configs/data.json")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    data_cfg = load_json(args.data_config)
    device = get_device()
    train_frame, _valid, test_frame = load_splits(data_cfg)
    print(f"Held-out test rows: {len(test_frame)} (not embedded)")
    del test_frame

    seed = int(data_cfg["seed"])
    subset = sample_class_rows(train_frame, ALL_GROUP_COLUMNS, PER_GROUP, seed)
    subset = with_background(train_frame, subset, PER_GROUP, seed)
    print(f"Pretrained geometry sample n={len(subset)}")

    model = ToxicityClassifier(data_cfg["model_name"]).to(device)
    model.eval()
    embeddings, embedded = embed_cls(
        model,
        subset,
        BertTokenizer.from_pretrained(data_cfg["model_name"]),
        int(data_cfg["max_length"]),
        EMBED_BATCH,
        device,
    )
    output_dir = Path(args.output_dir or run_dir("geometry"))
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_tsne(
        embeddings,
        embedded["label"].to_numpy(),
        embedded["toxicity"].to_numpy(),
        output_dir / "tsne.png",
        seed=seed,
    )
    for family, columns in GROUP_COLUMNS.items():
        _write_family(family, columns, embeddings, embedded, output_dir, seed)
    _plot_plane(output_dir)
    print(f"Wrote pretrained geometry under {output_dir}")


def _plot_plane(output_dir):
    families = []
    for family in GROUP_COLUMNS:
        path = output_dir / f"{family}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        families.append((family, payload["nontoxic"]))
    if not families:
        return
    plot_centroid_plane(
        families, output_dir / "pretrained_centroid_plane.png",
    )


def _write_family(family, columns, embeddings, embedded, output_dir, seed):
    family_embeddings, frame = family_slice(embeddings, embedded, columns)
    labels = frame["label"].to_numpy()
    if (labels == 0).sum() == 0 or (labels == 1).sum() == 0:
        print(f"  {family}: skip, sample needs both labels")
        return
    geometry = geometry_report(family_embeddings, frame, family)
    (output_dir / f"{family}.json").write_text(json.dumps(geometry, indent=2))
    nontoxic = geometry["nontoxic"]
    if len(nontoxic["groups"]) >= 2:
        plot_distance_matrix(
            nontoxic["distance"],
            nontoxic["groups"],
            output_dir / f"{family}_distance_nontoxic.png",
        )
    plot_tsne_groups(
        family_embeddings,
        primary_names(frame, columns),
        output_dir / f"{family}_tsne_groups.png",
        seed=seed,
    )
    spread = _mean_spread(nontoxic["distance"])
    spread_text = "n/a" if spread is None else f"{spread:.4f}"
    print(
        f"  {family}: nontoxic centroid spread={spread_text}"
        f" n={geometry['n']}"
    )


if __name__ == "__main__":
    main()
