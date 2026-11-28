"""Toxicity direction v_t = mean(toxic CLS) - mean(non-toxic CLS).

Contrastive training normalizes this vector and uses it in the loss.
The subgroup-distance trainer only logs its norm.
"""

import torch


@torch.no_grad()
def toxicity_mean_difference(model, loader, device, max_samples):
    """Unnormalized mean difference from up to max_samples rows of this loader."""
    was_training = model.training
    model.eval()
    toxic = []
    nontoxic = []
    seen = 0
    for batch in loader:
        if seen >= max_samples:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"]
        _logits, embeddings = model(input_ids, attention_mask, return_embeddings=True)
        embeddings = embeddings.detach().cpu()
        for vector, label in zip(embeddings, labels):
            if int(label) == 1:
                toxic.append(vector)
            else:
                nontoxic.append(vector)
        seen += int(labels.shape[0])
    if was_training:
        model.train()
    if not toxic or not nontoxic:
        return None
    return torch.stack(toxic).mean(dim=0) - torch.stack(nontoxic).mean(dim=0)
