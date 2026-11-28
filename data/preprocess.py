"""Load the Jigsaw csv and cut one shared train / valid / test split.

The split is stratified on the toxicity label and on whether any gender, race,
or religion identity is mentioned. It is computed on the full prepared table
(or on a stratified random subsample when max_samples is set). It is not a
slice of the first N rows.

Train, valid, and test row ids are disjoint. The test ids are written to
outputs/splits and reused by later train and eval runs, so checkpoint
selection cannot silently move onto the test set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data.identities import ALL_GROUP_COLUMNS

_ROOT = Path(__file__).resolve().parents[1]


def prepare_frame(raw, threshold):
    """Keep the columns training and eval need, and drop empty comments."""
    if "comment_text" not in raw.columns or "target" not in raw.columns:
        raise ValueError("CSV must contain comment_text and target.")

    frame = raw.copy()
    frame["comment_text"] = frame["comment_text"].fillna("").astype(str)
    frame = frame[frame["comment_text"].str.len() > 0].copy()
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    frame = frame.dropna(subset=["target"]).copy()

    missing = [column for column in ALL_GROUP_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing identity columns: {missing}")

    prepared = pd.DataFrame(
        {
            "text": frame["comment_text"].to_numpy(),
            "toxicity": frame["target"].to_numpy(dtype=np.float32),
        }
    )
    prepared["label"] = (prepared["toxicity"] >= 0.5).astype(np.int64)
    for column in ALL_GROUP_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        prepared[column] = values.to_numpy(dtype=np.float32)
    mentioned = (prepared[ALL_GROUP_COLUMNS] >= threshold).any(axis=1)
    prepared["any_identity"] = mentioned.astype(np.int64)
    prepared["row_id"] = np.arange(len(prepared), dtype=np.int64)
    return prepared


def resolve_csv(csv_path):
    """Path from configs/data.json, relative to the repo root."""
    path = Path(csv_path)
    if not path.is_absolute():
        path = _ROOT / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Jigsaw csv not found at {path}. "
            "Download the Kaggle train file to datasets/jigsaw/train.csv.gz, "
            "or set csv_path in configs/data.json."
        )
    return path


def load_jigsaw(csv_path, threshold):
    path = resolve_csv(csv_path)
    prepared = prepare_frame(pd.read_csv(path), threshold)
    print(f"Loaded {len(prepared)} comments from {path}")
    return prepared


def split_cache_path(cfg, root="outputs/splits"):
    samples = cfg.get("max_samples")
    sample_tag = "all" if not samples else str(int(samples))
    name = (
        f"seed{int(cfg['seed'])}"
        f"_test{float(cfg['test_size']):.4f}"
        f"_valid{float(cfg['valid_size']):.4f}"
        f"_thr{float(cfg['identity_threshold']):.2f}"
        f"_n{sample_tag}.npz"
    )
    return Path(root) / name


def _stratify_labels(frame):
    key = frame["label"].astype(str) + "_" + frame["any_identity"].astype(str)
    if key.value_counts().min() < 2:
        if frame["label"].value_counts().min() < 2:
            return None
        return frame["label"]
    return key


def _assert_disjoint(train, valid, test):
    train_ids = set(train["row_id"].tolist())
    valid_ids = set(valid["row_id"].tolist())
    test_ids = set(test["row_id"].tolist())
    if train_ids & valid_ids or train_ids & test_ids or valid_ids & test_ids:
        raise RuntimeError("Train, valid, and test row ids overlap.")
    return train_ids, valid_ids, test_ids


def describe_splits(train, valid, test):
    _assert_disjoint(train, valid, test)
    print("Split (disjoint row ids; test is held out of training)")
    for name, frame in ("train", train), ("valid", valid), ("test", test):
        print(
            f"  {name:5} n={len(frame):8d}"
            f"  toxic={frame['label'].mean():.4f}"
            f"  any_identity={frame['any_identity'].mean():.4f}"
        )


def split_frame(frame, seed, test_size, valid_size, max_samples=None):
    """Stratified train / valid / test. test_size and valid_size are fractions of the working table."""
    if test_size <= 0 or valid_size <= 0 or test_size + valid_size >= 1:
        raise ValueError("test_size and valid_size must be positive and sum to less than 1.")

    work = frame
    if max_samples is not None and len(work) > int(max_samples):
        work, _unused = train_test_split(
            work,
            train_size=int(max_samples),
            random_state=seed,
            stratify=_stratify_labels(work),
        )

    trainval, test = train_test_split(
        work,
        test_size=test_size,
        random_state=seed,
        stratify=_stratify_labels(work),
    )
    valid_fraction = valid_size / (1.0 - test_size)
    train, valid = train_test_split(
        trainval,
        test_size=valid_fraction,
        random_state=seed,
        stratify=_stratify_labels(trainval),
    )
    train = train.reset_index(drop=True)
    valid = valid.reset_index(drop=True)
    test = test.reset_index(drop=True)
    describe_splits(train, valid, test)
    return train, valid, test


def _rows_by_id(frame, row_ids):
    missing = np.setdiff1d(row_ids, frame["row_id"].to_numpy())
    if len(missing):
        raise RuntimeError(
            f"Split cache has {len(missing)} row ids that are not in the prepared csv."
        )
    lookup = frame.set_index("row_id", drop=False)
    return lookup.loc[list(row_ids)].reset_index(drop=True)


def _write_split(path, frame, train, valid, test):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train=train["row_id"].to_numpy(dtype=np.int64),
        valid=valid["row_id"].to_numpy(dtype=np.int64),
        test=test["row_id"].to_numpy(dtype=np.int64),
        n_rows=np.array([len(frame)], dtype=np.int64),
    )
    print(f"Wrote split cache to {path}")


def _read_split(frame, path):
    blob = np.load(path)
    n_rows = int(blob["n_rows"][0])
    if n_rows != len(frame):
        raise RuntimeError(
            f"{path} was built for {n_rows} rows, but this csv prepared to {len(frame)}. "
            "Delete that cache if the csv or the preprocessor changed."
        )
    train = _rows_by_id(frame, blob["train"])
    valid = _rows_by_id(frame, blob["valid"])
    test = _rows_by_id(frame, blob["test"])
    print(f"Loaded split cache from {path}")
    describe_splits(train, valid, test)
    return train, valid, test


def load_or_create_splits(frame, cfg):
    path = split_cache_path(cfg)
    if path.exists():
        return _read_split(frame, path)
    print(
        "Creating a stratified split on label x any gender/race/religion mention. "
        "Test rows are not used for training or checkpoint selection."
    )
    train, valid, test = split_frame(
        frame,
        seed=int(cfg["seed"]),
        test_size=float(cfg["test_size"]),
        valid_size=float(cfg["valid_size"]),
        max_samples=cfg.get("max_samples"),
    )
    _write_split(path, frame, train, valid, test)
    return train, valid, test


def load_splits(data_cfg):
    frame = load_jigsaw(data_cfg["csv_path"], float(data_cfg["identity_threshold"]))
    return load_or_create_splits(frame, data_cfg)
