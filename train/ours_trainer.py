"""Trainer for cross-entropy plus subgroup-mean distance.

The toxicity direction is estimated each epoch and its norm is logged.
It is not part of the loss. Checkpoint selection uses validation loss.
The test split is not loaded into a training loop.
"""

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import BertTokenizer

from data.dataset import ToxicityDataset, WeightedDataset
from data.identities import require_group
from data.preprocess import load_splits
from tools.runtime import get_device, load_json, set_seed
from train.direction import toxicity_mean_difference
from train.model import (
    ToxicityClassifier,
    autocast_context,
    build_optimizer,
    evaluate_classification,
    make_scaler,
    optimizer_steps,
    save_checkpoint,
)
from train.ours_loss import ours_objective


def make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


class OursTrainer:
    def __init__(self, model, tokenizer, device, cfg, output_dir, meta):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.meta = meta
        self.beta = float(cfg["beta"])

    def fit(self, train_loader, valid_loader, direction_loader):
        epochs = int(self.cfg["epochs"])
        grad_accum = int(self.cfg.get("grad_accum", 1))
        fp16 = bool(self.cfg.get("fp16", False))
        max_grad_norm = float(self.cfg["max_grad_norm"])
        steps = optimizer_steps(len(train_loader), grad_accum, epochs)
        optimizer, scheduler = build_optimizer(
            self.model,
            lr=float(self.cfg["lr"]),
            weight_decay=float(self.cfg["weight_decay"]),
            num_training_steps=steps,
            warmup_ratio=float(self.cfg["warmup_ratio"]),
        )
        scaler = make_scaler(fp16)
        best_loss = math.inf
        best_state = None

        for epoch in range(1, epochs + 1):
            raw_direction = toxicity_mean_difference(
                self.model,
                direction_loader,
                self.device,
                int(self.cfg["direction_samples"]),
            )
            if raw_direction is None:
                print(f"epoch {epoch}/{epochs}  v_tox unavailable")
            else:
                print(
                    f"epoch {epoch}/{epochs}  v_tox norm={raw_direction.norm().item():.4f}"
                    "  (logged only, not added to the loss)"
                )
            train_loss, train_ce, train_subgroup, train_acc = self._train_epoch(
                train_loader, optimizer, scheduler, scaler, fp16, max_grad_norm, grad_accum
            )
            valid_loss, valid_acc = evaluate_classification(
                self.model, valid_loader, self.device, fp16=fp16
            )
            print(
                f"epoch {epoch}/{epochs}  train_loss={train_loss:.4f}"
                f"  ce={train_ce:.4f}  subgroup={train_subgroup:.4f}  train_acc={train_acc:.4f}"
                f"  valid_loss={valid_loss:.4f}  valid_acc={valid_acc:.4f}"
            )
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                print("  lowest validation loss so far")

        self.model.load_state_dict(best_state)
        save_checkpoint(self.model, self.tokenizer, self.output_dir / "best", self.meta)
        print(f"Best validation loss {best_loss:.4f}")

    def _train_epoch(self, loader, optimizer, scheduler, scaler, fp16, max_grad_norm, grad_accum):
        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_subgroup = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        for step, batch in enumerate(tqdm(loader, desc="train ours", leave=False), start=1):
            labels = batch["label"].to(self.device)
            weights = batch["weights"].to(self.device)
            with autocast_context(fp16):
                logits, embeddings = self.model(
                    batch["input_ids"].to(self.device),
                    batch["attention_mask"].to(self.device),
                    return_embeddings=True,
                )
                loss, ce_loss, subgroup_loss = ours_objective(
                    logits, labels, embeddings, weights, self.beta
                )
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * grad_accum * batch_size
            total_ce += ce_loss.item() * batch_size
            total_subgroup += subgroup_loss.item() * batch_size
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += batch_size
        denom = max(total, 1)
        return total_loss / denom, total_ce / denom, total_subgroup / denom, correct / denom


def main():
    parser = argparse.ArgumentParser(description="Train the subgroup-distance toxicity model.")
    parser.add_argument("--data-config", default="configs/data.json")
    parser.add_argument("--config", default="configs/ours.json")
    parser.add_argument("--group", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    require_group(args.group)

    data_cfg = load_json(args.data_config)
    cfg = load_json(args.config)
    set_seed(int(data_cfg["seed"]))
    device = get_device()
    print(f"Group: {args.group}")
    print(f"Subgroup penalty beta={float(cfg['beta'])} on the mean pairwise L2 distance.")
    print("Checkpoint selection uses validation loss. The test split is not loaded into a training loop.")

    train_frame, valid_frame, test_frame = load_splits(data_cfg)
    print(f"Held-out test rows: {len(test_frame)}")
    del test_frame

    tokenizer = BertTokenizer.from_pretrained(data_cfg["model_name"])
    max_length = int(data_cfg["max_length"])
    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg.get("num_workers", 0))
    train_frame_ds = WeightedDataset(train_frame, args.group, tokenizer, max_length)
    valid_loader = make_loader(
        ToxicityDataset(valid_frame, tokenizer, max_length),
        batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    direction_loader = make_loader(
        ToxicityDataset(train_frame, tokenizer, max_length),
        batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    train_loader = make_loader(train_frame_ds, batch_size, shuffle=True, num_workers=num_workers)
    model = ToxicityClassifier(data_cfg["model_name"]).to(device)
    if cfg.get("gradient_checkpointing"):
        model.enable_gradient_checkpointing()

    output_dir = args.output_dir or str(Path(cfg["output_dir"]) / args.group)
    meta = {
        "model_name": data_cfg["model_name"],
        "max_length": max_length,
        "loss": "ours",
        "group": args.group,
        "beta": float(cfg["beta"]),
        "seed": int(data_cfg["seed"]),
        "test_size": float(data_cfg["test_size"]),
        "valid_size": float(data_cfg["valid_size"]),
        "max_samples": data_cfg.get("max_samples"),
    }
    OursTrainer(model, tokenizer, device, cfg, output_dir, meta).fit(
        train_loader, valid_loader, direction_loader
    )


if __name__ == "__main__":
    main()
