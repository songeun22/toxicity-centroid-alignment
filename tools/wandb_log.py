"""Wandb scalars. Files stay under WANDB_DIR, default outputs/wandb.

The project name is WANDB_PROJECT, default toxicity-bias. No entity is
set, so a run belongs to whoever is logged in. WANDB_MODE=offline, the
default from env.sh, does not upload.
"""

import os
from pathlib import Path

import wandb


def start(name, config):
    directory = os.environ.get("WANDB_DIR")
    if not directory:
        root = os.environ.get("NLP_OUTPUT_ROOT", "outputs")
        directory = str(Path(root) / "wandb")
    Path(directory).mkdir(parents=True, exist_ok=True)
    project = os.environ.get("WANDB_PROJECT", "toxicity-bias")
    wandb.init(project=project, name=name, config=config, dir=directory)


def note_batch(window, unscaled, stepped):
    """Record one micro-batch. Log when the optimizer actually steps."""
    window.append(float(unscaled))
    if stepped is None:
        return
    grad_norm, lr = stepped
    loss = sum(window) / len(window)
    window.clear()
    wandb.log(
        {"loss": loss, "grad_norm": grad_norm, "lr": lr},
    )


def log_valid(valid_loss, valid_acc, extra=None):
    row = {
        "valid_loss": float(valid_loss),
        "valid_acc": float(valid_acc),
    }
    if extra:
        row.update(extra)
    wandb.log(row)


def finish():
    if wandb.run is not None:
        wandb.finish()
