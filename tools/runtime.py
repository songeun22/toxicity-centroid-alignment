"""Small helpers shared by train and eval entrypoints."""

import json
import random

import numpy as np
import torch


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    return device
