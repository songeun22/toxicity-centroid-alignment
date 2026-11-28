"""Class-conditional group centroids for the subgroup penalty.

Each row keeps its own toxicity label and identity scores. Nothing is
paired with another comment. Epoch centroids are a stop-gradient target,
so a group missing from the micro-batch still attracts the groups that
are present.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.dataset import WeightedDataset
from data.identities import require_group
from train.model import autocast_context


def sample_class_rows(frame, columns, per_group, seed):
    """At most per_group rows for each column and label."""
    rng = np.random.default_rng(seed)
    labels = frame["label"].to_numpy()
    pools = []
    for column in columns:
        weights = frame[column].to_numpy()
        for label in (0, 1):
            pool = np.flatnonzero((labels == label) & (weights > 0))
            if len(pool) > per_group:
                pool = rng.choice(pool, size=per_group, replace=False)
            if len(pool):
                pools.append(np.asarray(pool))
    if not pools:
        raise RuntimeError("No identity-weighted rows to estimate centroids.")
    index = np.unique(np.concatenate(pools))
    return frame.iloc[index].reset_index(drop=True)


def estimate_centroids(
    model,
    frame,
    group,
    tokenizer,
    max_length,
    batch_size,
    device,
    per_group,
    seed,
    fp16,
):
    """Detached [groups, hidden] means for label 0 and label 1."""
    columns = require_group(group)
    subset = sample_class_rows(frame, columns, per_group, seed)
    _print_sample(subset, columns)
    dataset = WeightedDataset(subset, group, tokenizer, max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    hidden = model.bert.config.hidden_size
    return _embed_means(model, loader, device, len(columns), hidden, fp16)


def centroid_spread(centroids):
    """Sum over labels of the mean pairwise L2 between present centroids."""
    total = 0.0
    found = False
    for means in centroids.values():
        present = means.norm(dim=-1) > 0
        kept = means[present]
        if kept.size(0) < 2:
            continue
        distance = torch.cdist(kept, kept, p=2)
        index = torch.triu_indices(
            kept.size(0), kept.size(0), offset=1, device=kept.device
        )
        total += float(distance[index[0], index[1]].mean())
        found = True
    if not found:
        return None
    return total


def class_conditional_penalty(embeddings, labels, weights, centroids):
    """Sum of the two class-wise mean distances."""
    unit = F.normalize(embeddings.float(), dim=-1)
    total = unit.new_zeros(())
    for label in (0, 1):
        mask = labels == label
        if int(mask.sum()) == 0:
            continue
        target = None if centroids is None else centroids.get(label)
        term = _toward_centroids(unit[mask], weights[mask], target)
        if term is not None:
            total = total + term
    return total


def _print_sample(frame, columns):
    labels = frame["label"].to_numpy()
    smallest = None
    for column in columns:
        weights = frame[column].to_numpy() > 0
        for label in (0, 1):
            count = int((weights & (labels == label)).sum())
            if smallest is None or count < smallest[0]:
                smallest = (count, column, label)
    count, column, label = smallest
    side = "nontoxic" if label == 0 else "toxic"
    print(
        f"Centroid sample n={len(frame)}"
        f"  smallest bucket {column} {side} n={count}"
    )


def _toward_centroids(unit, weights, target):
    means, present = _batch_means(unit, weights)
    if target is None:
        return _inbatch_pairwise(means, present)
    target = target.detach().to(device=unit.device, dtype=unit.dtype)
    ok = torch.isfinite(target).all(dim=-1) & (target.norm(dim=-1) > 0)
    return _pairs(means, present, target, ok)


def _batch_means(unit, weights):
    weights = weights.to(dtype=unit.dtype)
    mass = weights.sum(dim=0)
    present = mass > 0
    means = (weights.transpose(0, 1) @ unit) / mass.clamp(min=1e-6).unsqueeze(1)
    means = F.normalize(means, dim=-1)
    empty = ~present.unsqueeze(1)
    means = torch.where(empty, torch.zeros_like(means), means)
    return means, present


def _pairs(means, present, target, ok):
    distance = torch.cdist(means, target, p=2)
    pair = present.unsqueeze(1) & ok.unsqueeze(0)
    eye = torch.eye(means.size(0), device=means.device, dtype=torch.bool)
    pair = pair & ~eye
    if int(pair.sum()) == 0:
        return None
    return distance[pair].mean()


def _inbatch_pairwise(means, present):
    if int(present.sum()) < 2:
        return None
    kept = means[present]
    distance = torch.cdist(kept, kept, p=2)
    count = kept.size(0)
    index = torch.triu_indices(count, count, offset=1, device=kept.device)
    return distance[index[0], index[1]].mean()


@torch.no_grad()
def _embed_means(model, loader, device, n_groups, hidden, fp16):
    was_training = model.training
    model.eval()
    sums = torch.zeros(2, n_groups, hidden)
    mass = torch.zeros(2, n_groups)
    for batch in tqdm(loader, desc="centroids", leave=False):
        embeddings = _batch_unit(model, batch, device, fp16)
        _accumulate(
            sums,
            mass,
            embeddings,
            batch["label"],
            batch["weights"].float(),
        )
    if was_training:
        model.train()
    return _pack(sums, mass)


def _batch_unit(model, batch, device, fp16):
    with autocast_context(fp16):
        _logits, embeddings = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            return_embeddings=True,
        )
    return F.normalize(embeddings.detach().float().cpu(), dim=-1)


def _accumulate(sums, mass, embeddings, labels, weights):
    for label in (0, 1):
        pick = labels == label
        if not bool(pick.any()):
            continue
        column = weights[pick]
        sums[label] += column.transpose(0, 1) @ embeddings[pick]
        mass[label] += column.sum(dim=0)


def _pack(sums, mass):
    centroids = {}
    for label in (0, 1):
        present = mass[label] > 0
        means = torch.zeros_like(sums[label])
        if bool(present.any()):
            raw = sums[label][present] / mass[label][present].unsqueeze(1)
            means[present] = F.normalize(raw, dim=-1)
        centroids[label] = means
    return centroids
