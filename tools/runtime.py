"""Small helpers shared by train and eval entrypoints."""

import json
import os
import random
from pathlib import Path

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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Refusing to run on CPU.")
    device = torch.device("cuda")
    print(f"Device: {device}")
    return device


def run_dir(leaf, group=None):
    """Checkpoint and figure root. Default is outputs/ under the repo."""
    root = os.environ.get("NLP_OUTPUT_ROOT", "outputs")
    path = Path(root) / leaf
    if group is not None:
        path = path / group
    return path
