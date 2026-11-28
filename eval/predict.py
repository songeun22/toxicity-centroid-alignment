"""Held-out prediction for a saved checkpoint."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.dataset import ToxicityDataset


@torch.no_grad()
def predict_labels(model, frame, tokenizer, max_length, batch_size, device):
    dataset = ToxicityDataset(frame, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    predictions = []
    for batch in tqdm(loader, desc="predict", leave=False):
        logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )
        predictions.append(logits.argmax(dim=-1).cpu().numpy())
    if not predictions:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(predictions)
