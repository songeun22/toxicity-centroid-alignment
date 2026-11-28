"""CLS geometry on a frame: toxicity direction, TAS, and the pairwise distance matrix."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.dataset import ToxicityDataset
from data.identities import require_group


@torch.no_grad()
def embed_cls(model, frame, tokenizer, max_length, batch_size, device, max_samples=None, seed=0):
    work = frame
    if max_samples is not None and len(frame) > max_samples:
        work = frame.sample(n=int(max_samples), random_state=seed)
    dataset = ToxicityDataset(work, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    chunks = []
    for batch in tqdm(loader, desc="embed", leave=False):
        _logits, embeddings = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            return_embeddings=True,
        )
        chunks.append(embeddings.detach().cpu().numpy())
    if not chunks:
        return np.zeros((0, 0), dtype=np.float32), work.reset_index(drop=True)
    return np.concatenate(chunks, axis=0), work.reset_index(drop=True)


def _unit_rows(embeddings):
    rows = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.clip(norms, 1e-8, None)


def slice_geometry(unit, weights, columns, direction_unit):
    """Pairwise chord length and TAS for means of L2-normalized CLS rows."""
    present = weights.sum(axis=0) > 0
    names = [column for column, keep in zip(columns, present) if keep]
    if not names:
        return {"groups": [], "tas": {}, "distance": []}
    kept = weights[:, present]
    means = (unit.T @ kept) / np.clip(kept.sum(axis=0), 1e-6, None)
    norms = np.linalg.norm(means, axis=0, keepdims=True)
    means = means / np.clip(norms, 1e-8, None)
    tas = {
        name: float(np.dot(means[:, index], direction_unit))
        for index, name in enumerate(names)
    }
    if len(names) < 2:
        return {"groups": names, "tas": tas, "distance": []}
    diff = means[:, :, None] - means[:, None, :]
    distance = np.linalg.norm(diff, axis=0)
    return {"groups": names, "tas": tas, "distance": distance.tolist()}


def geometry_report(embeddings, frame, group):
    """v_t from raw CLS. Distances use means of L2-normalized CLS rows."""
    labels = frame["label"].to_numpy()
    raw = np.asarray(embeddings, dtype=np.float64)
    toxic = raw[labels == 1]
    nontoxic = raw[labels == 0]
    if len(toxic) == 0 or len(nontoxic) == 0:
        raise ValueError("Need both toxic and non-toxic rows to estimate v_t.")
    direction = toxic.mean(axis=0) - nontoxic.mean(axis=0)
    direction_unit = direction / (np.linalg.norm(direction) + 1e-8)
    columns = require_group(group)
    weights = frame[columns].to_numpy(dtype=np.float64)
    unit = _unit_rows(raw)
    marginal = slice_geometry(unit, weights, columns, direction_unit)
    return {
        "n": int(len(frame)),
        "v_tox_norm": float(np.linalg.norm(direction)),
        "groups": marginal["groups"],
        "tas": marginal["tas"],
        "distance": marginal["distance"],
        "nontoxic": slice_geometry(
            unit[labels == 0],
            weights[labels == 0],
            columns,
            direction_unit,
        ),
        "toxic": slice_geometry(
            unit[labels == 1],
            weights[labels == 1],
            columns,
            direction_unit,
        ),
    }
