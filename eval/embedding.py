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


def geometry_report(embeddings, frame, group):
    """v_t from every embedded row. Subgroup means use raw identity weights."""
    labels = frame["label"].to_numpy()
    toxic = embeddings[labels == 1]
    nontoxic = embeddings[labels == 0]
    if len(toxic) == 0 or len(nontoxic) == 0:
        raise ValueError("Need both toxic and non-toxic rows to estimate v_t.")
    direction = toxic.mean(axis=0) - nontoxic.mean(axis=0)
    direction_norm = np.linalg.norm(direction) + 1e-8
    direction_unit = direction / direction_norm

    columns = require_group(group)
    weights = frame[columns].to_numpy(dtype=np.float64)
    present = weights.sum(axis=0) > 0
    names = [column for column, keep in zip(columns, present) if keep]
    if not names:
        return {
            "n": int(len(frame)),
            "v_tox_norm": float(np.linalg.norm(direction)),
            "groups": [],
            "tas": {},
            "distance": [],
        }
    weights = weights[:, present]
    means = (embeddings.T @ weights) / np.clip(weights.sum(axis=0), 1e-6, None)

    tas = {}
    for index, name in enumerate(names):
        centroid = means[:, index]
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        tas[name] = float(np.dot(centroid, direction_unit))

    diff = means[:, :, None] - means[:, None, :]
    distance = np.linalg.norm(diff, axis=0)
    return {
        "n": int(len(frame)),
        "v_tox_norm": float(np.linalg.norm(direction)),
        "groups": names,
        "tas": tas,
        "distance": distance.tolist(),
    }
