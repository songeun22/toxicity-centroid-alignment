"""Cross-entropy plus class-conditional distance between subgroup means."""

import torch.nn as nn

from train.centroids import class_conditional_penalty


def ours_objective(
    logits, labels, embeddings, weights, beta, centroids, criterion=None
):
    criterion = criterion or nn.CrossEntropyLoss()
    ce_loss = criterion(logits, labels)
    subgroup_loss = class_conditional_penalty(
        embeddings, labels, weights, centroids
    )
    subgroup_loss = subgroup_loss.to(dtype=ce_loss.dtype)
    return ce_loss + beta * subgroup_loss, ce_loss, subgroup_loss
