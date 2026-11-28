"""Cross-entropy plus a margin ranking on the toxicity direction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=0.5, lambda_weight=0.1):
        super().__init__()
        self.margin = margin
        self.lambda_weight = lambda_weight
        self.ce = nn.CrossEntropyLoss()
        self.direction = None

    def set_direction(self, raw_direction):
        if raw_direction is None:
            self.direction = None
            return
        self.direction = F.normalize(raw_direction, dim=0).detach()

    def forward(self, logits, labels, positive_embeddings, negative_embeddings):
        ce_loss = self.ce(logits, labels)
        if self.direction is None:
            zero = logits.new_zeros(())
            return ce_loss, ce_loss.detach(), zero
        direction = self.direction.to(logits.device).unsqueeze(0)
        positive = F.normalize(positive_embeddings, dim=1)
        negative = F.normalize(negative_embeddings, dim=1)
        cosine_positive = F.cosine_similarity(positive, direction.expand(positive.size(0), -1), dim=1)
        cosine_negative = F.cosine_similarity(negative, direction.expand(negative.size(0), -1), dim=1)
        contrastive = torch.clamp(self.margin + cosine_positive - cosine_negative, min=0).mean()
        return ce_loss + self.lambda_weight * contrastive, ce_loss.detach(), contrastive.detach()
