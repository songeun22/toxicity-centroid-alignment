"""Valid loss against wall-clock hours, from the caller's wandb project."""

import os

import wandb

from tools.plots import plot_valid_loss_time
from tools.runtime import run_dir


def _wanted(name):
    return (
        name == "baseline"
        or name.startswith("cl-")
        or name.startswith("ours-")
    )


def _label(name):
    kind, _, family = name.partition("-")
    if kind == "baseline" or not family:
        return kind
    return f"{kind} {family}"


def _curve(run):
    hours = []
    losses = []
    rows = run.history(keys=["valid_loss", "_runtime"], pandas=False)
    for row in rows:
        loss = row.get("valid_loss")
        runtime = row.get("_runtime")
        if loss is None or runtime is None:
            continue
        hours.append(float(runtime) / 3600.0)
        losses.append(float(loss))
    return hours, losses


def main():
    project = os.environ.get("WANDB_PROJECT", "toxicity-bias")
    entity = os.environ.get("WANDB_ENTITY") or wandb.Api().default_entity
    series = []
    for run in wandb.Api().runs(f"{entity}/{project}"):
        if not _wanted(run.name):
            continue
        hours, losses = _curve(run)
        if not hours:
            continue
        series.append((_label(run.name), hours, losses))
    if not series:
        print("No validation points yet. They appear at the end of an epoch.")
        return
    plot_valid_loss_time(series, run_dir("curves") / "valid_loss.png")


if __name__ == "__main__":
    main()
