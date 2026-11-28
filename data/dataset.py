"""Torch datasets. Each one is built from a single split, never from the full csv."""

import numpy as np
import torch
from torch.utils.data import Dataset

from data.identities import require_group


def encode_text(tokenizer, text, max_length):
    encoded = tokenizer(
        str(text),
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )
    return encoded["input_ids"].squeeze(0), encoded["attention_mask"].squeeze(0)


class ToxicityDataset(Dataset):
    """Text and binary toxicity label."""

    def __init__(self, frame, tokenizer, max_length):
        self.texts = frame["text"].tolist()
        self.labels = frame["label"].to_numpy(dtype=np.int64)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        input_ids, attention_mask = encode_text(self.tokenizer, self.texts[index], self.max_length)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(int(self.labels[index]), dtype=torch.long),
        }


class ContrastiveDataset(Dataset):
    """Anchor text plus a positive and a negative drawn from this split only.

    Positive pool: non-toxic comments that mention the group.
    Negative pool: non-toxic comments that do not mention the group.
    """

    def __init__(self, frame, group, tokenizer, max_length, threshold):
        self.tokenizer = tokenizer
        self.max_length = max_length
        columns = require_group(group)
        labels = frame["label"].to_numpy()
        mentioned = (frame[columns].to_numpy() >= threshold).any(axis=1)
        nontoxic = labels == 0

        self.texts = frame["text"].tolist()
        self.labels = labels.astype(np.int64)
        self.positive_texts = frame.iloc[np.flatnonzero(nontoxic & mentioned)]["text"].tolist()
        self.negative_texts = frame.iloc[np.flatnonzero(nontoxic & ~mentioned)]["text"].tolist()
        print(
            f"[{group}] contrastive pools from this split only: "
            f"identity non-toxic={len(self.positive_texts)}, "
            f"other non-toxic={len(self.negative_texts)}"
        )
        if not self.positive_texts or not self.negative_texts:
            print(f"[{group}] a contrastive pool is empty; empty draws fall back to the anchor text.")

    def __len__(self):
        return len(self.texts)

    def _draw(self, pool, fallback):
        if not pool:
            return fallback
        return pool[int(np.random.randint(len(pool)))]

    def __getitem__(self, index):
        anchor = self.texts[index]
        positive = self._draw(self.positive_texts, anchor)
        negative = self._draw(self.negative_texts, anchor)
        anchor_ids, anchor_mask = encode_text(self.tokenizer, anchor, self.max_length)
        positive_ids, positive_mask = encode_text(self.tokenizer, positive, self.max_length)
        negative_ids, negative_mask = encode_text(self.tokenizer, negative, self.max_length)
        return {
            "input_ids": anchor_ids,
            "attention_mask": anchor_mask,
            "label": torch.tensor(int(self.labels[index]), dtype=torch.long),
            "pos_input_ids": positive_ids,
            "pos_attention_mask": positive_mask,
            "neg_input_ids": negative_ids,
            "neg_attention_mask": negative_mask,
        }


class WeightedDataset(Dataset):
    """Text, label, and the raw identity weights for one group.

    Weights stay continuous. A comment that does not mention the group has a
    zero weight vector and does not move that group's mean.
    """

    def __init__(self, frame, group, tokenizer, max_length):
        self.texts = frame["text"].tolist()
        self.labels = frame["label"].to_numpy(dtype=np.int64)
        self.weights = frame[require_group(group)].to_numpy(dtype=np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        input_ids, attention_mask = encode_text(self.tokenizer, self.texts[index], self.max_length)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(int(self.labels[index]), dtype=torch.long),
            "weights": torch.from_numpy(self.weights[index].copy()),
        }
