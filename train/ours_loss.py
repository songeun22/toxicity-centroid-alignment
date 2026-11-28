"""Cross-entropy plus the mean pairwise distance between subgroup means.

The penalty is the mean L2 distance, with coefficient beta. It is not the
squared Frobenius norm written in the original README; beta is applied to the
mean of the pairwise distances, which is what fair_train.py optimized.
"""

import torch
import torch.nn as nn


def subgroup_pairwise_loss(embeddings, weights):
    """Mean L2 distance between weighted per-group mean embeddings in this batch.

    embeddings: [batch, hidden]
    weights: [batch, groups], raw identity scores. Zero weights drop that group.
    """
    weights = weights.to(dtype=embeddings.dtype)
    present = weights.sum(dim=0) > 0
    if int(present.sum()) < 2:
        return embeddings.new_zeros(())
    denominator = weights.sum(dim=0).clamp(min=1e-6)
    means = (embeddings.transpose(0, 1) @ weights) / denominator
    means = means[:, present].transpose(0, 1)
    distance = torch.cdist(means, means, p=2)
    index = torch.triu_indices(distance.size(0), distance.size(0), offset=1, device=distance.device)
    return distance[index[0], index[1]].mean()


def ours_objective(logits, labels, embeddings, weights, beta, criterion=None):
    criterion = criterion or nn.CrossEntropyLoss()
    ce_loss = criterion(logits, labels)
    subgroup_loss = subgroup_pairwise_loss(embeddings, weights)
    return ce_loss + beta * subgroup_loss, ce_loss, subgroup_loss
