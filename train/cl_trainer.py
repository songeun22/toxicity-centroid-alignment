"""CE baseline and contrastive trainers.

Both fit on the train split and keep the checkpoint with the lowest validation
loss. Neither constructs a loader over the test split.
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import BertTokenizer

from data.dataset import ContrastiveDataset, ToxicityDataset
from data.identities import require_group
from data.preprocess import load_splits
from tools.runtime import get_device, load_json, run_dir, set_seed
from tools.wandb_log import finish, log_valid, note_batch, start
from train.cl_loss import ContrastiveLoss
from train.direction import toxicity_mean_difference
from train.model import (
    ToxicityClassifier,
    autocast_context,
    build_optimizer,
    evaluate_classification,
    make_scaler,
    optimizer_step,
    optimizer_steps,
    save_checkpoint,
)


def make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


class CETrainer:
    """Standard toxicity classifier: cross-entropy only."""

    def __init__(self, model, tokenizer, device, cfg, output_dir, meta):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.meta = meta
        self.criterion = nn.CrossEntropyLoss()

    def fit(self, train_loader, valid_loader):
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
        self._window = []

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self._train_epoch(
                train_loader,
                optimizer,
                scheduler,
                scaler,
                fp16,
                max_grad_norm,
                grad_accum,
            )
            valid_loss, valid_acc = evaluate_classification(
                self.model, valid_loader, self.device, fp16=fp16
            )
            print(
                f"epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}"
                f"  valid_loss={valid_loss:.4f}  valid_acc={valid_acc:.4f}"
            )
            log_valid(valid_loss, valid_acc)
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                print("  lowest validation loss so far")

        self.model.load_state_dict(best_state)
        save_checkpoint(self.model, self.tokenizer, self.output_dir / "best", self.meta)
        print(f"Best validation loss {best_loss:.4f}")

    def _train_epoch(
        self,
        loader,
        optimizer,
        scheduler,
        scaler,
        fp16,
        max_grad_norm,
        grad_accum,
    ):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        step = 0
        for batch in tqdm(loader, desc="train ce", leave=False):
            step += 1
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            with autocast_context(fp16):
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels) / grad_accum
            stepped = optimizer_step(
                loss, self.model, optimizer, scheduler, scaler,
                max_grad_norm, step, grad_accum, n_batches,
            )
            note_batch(self._window, loss.item() * grad_accum, stepped)
            total_loss += loss.item() * grad_accum * labels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
        return total_loss / max(total, 1), correct / max(total, 1)


class ContrastiveTrainer:
    """Cross-entropy plus the margin loss on identity vs other non-toxic text.

    Positive and negative texts come from the train split. The toxicity
    direction is re-estimated from the train split at the start of each epoch.
    """

    def __init__(self, model, tokenizer, device, cfg, output_dir, meta):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.meta = meta
        self.loss_fn = ContrastiveLoss(
            margin=float(cfg["margin"]),
            lambda_weight=float(cfg["lambda_contrast"]),
        )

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
        self._window = []

        for epoch in range(1, epochs + 1):
            raw_direction = toxicity_mean_difference(
                self.model,
                direction_loader,
                self.device,
                int(self.cfg["direction_samples"]),
            )
            self.loss_fn.set_direction(None if raw_direction is None else raw_direction.to(self.device))
            if raw_direction is None:
                print(f"epoch {epoch}/{epochs}  toxicity direction unavailable; this epoch uses CE only")
            else:
                print(f"epoch {epoch}/{epochs}  v_tox norm={raw_direction.norm().item():.4f}")
            train_loss, train_ce, train_contrast, train_acc = self._train_epoch(
                train_loader,
                optimizer,
                scheduler,
                scaler,
                fp16,
                max_grad_norm,
                grad_accum,
            )
            valid_loss, valid_acc = evaluate_classification(
                self.model, valid_loader, self.device, fp16=fp16
            )
            print(
                f"epoch {epoch}/{epochs}  train_loss={train_loss:.4f}"
                f"  ce={train_ce:.4f}  contrastive={train_contrast:.4f}  train_acc={train_acc:.4f}"
                f"  valid_loss={valid_loss:.4f}  valid_acc={valid_acc:.4f}"
            )
            log_valid(valid_loss, valid_acc)
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                print("  lowest validation loss so far")

        self.model.load_state_dict(best_state)
        save_checkpoint(self.model, self.tokenizer, self.output_dir / "best", self.meta)
        print(f"Best validation loss {best_loss:.4f}")

    def _train_epoch(
        self,
        loader,
        optimizer,
        scheduler,
        scaler,
        fp16,
        max_grad_norm,
        grad_accum,
    ):
        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_contrast = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        step = 0
        for batch in tqdm(loader, desc="train contrastive", leave=False):
            step += 1
            labels = batch["label"].to(self.device)
            with autocast_context(fp16):
                logits, positive, negative = self._triple(batch)
                loss, ce_loss, contrastive = self.loss_fn(
                    logits, labels, positive, negative
                )
                loss = loss / grad_accum
            stepped = optimizer_step(
                loss, self.model, optimizer, scheduler, scaler,
                max_grad_norm, step, grad_accum, n_batches,
            )
            note_batch(self._window, loss.item() * grad_accum, stepped)
            batch_size = labels.size(0)
            total_loss += loss.item() * grad_accum * batch_size
            total_ce += ce_loss.item() * batch_size
            total_contrast += contrastive.item() * batch_size
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += batch_size
        denom = max(total, 1)
        return (
            total_loss / denom,
            total_ce / denom,
            total_contrast / denom,
            correct / denom,
        )

    def _triple(self, batch):
        logits, _anchor = self.model(
            batch["input_ids"].to(self.device),
            batch["attention_mask"].to(self.device),
            return_embeddings=True,
        )
        _pos_logits, positive = self.model(
            batch["pos_input_ids"].to(self.device),
            batch["pos_attention_mask"].to(self.device),
            return_embeddings=True,
        )
        _neg_logits, negative = self.model(
            batch["neg_input_ids"].to(self.device),
            batch["neg_attention_mask"].to(self.device),
            return_embeddings=True,
        )
        return logits, positive, negative


def _build_model(data_cfg, cfg, device):
    model = ToxicityClassifier(data_cfg["model_name"]).to(device)
    if cfg.get("gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a CE baseline or a contrastive toxicity model.")
    parser.add_argument("--data-config", default="configs/data.json")
    parser.add_argument("--config", default="configs/cl.json")
    parser.add_argument("--loss", required=True, choices=["ce", "contrastive"])
    parser.add_argument("--group", default=None, help="Identity group for contrastive pairs.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    if args.loss == "contrastive":
        if not args.group:
            parser.error("--group is required when --loss contrastive")
        require_group(args.group)

    data_cfg = load_json(args.data_config)
    cfg = load_json(args.config)
    set_seed(int(data_cfg["seed"]))
    device = get_device()
    print(f"Loss: {args.loss}")
    if args.group:
        print(f"Group: {args.group}")
    print("Checkpoint selection uses validation loss. The test split is not loaded into a training loop.")

    train_frame, valid_frame, test_frame = load_splits(data_cfg)
    print(f"Held-out test rows: {len(test_frame)}")
    del test_frame

    tokenizer = BertTokenizer.from_pretrained(data_cfg["model_name"])
    max_length = int(data_cfg["max_length"])
    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg.get("num_workers", 0))
    train_loader = make_loader(
        ToxicityDataset(train_frame, tokenizer, max_length),
        batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    valid_loader = make_loader(
        ToxicityDataset(valid_frame, tokenizer, max_length),
        batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    model = _build_model(data_cfg, cfg, device)
    meta = {
        "model_name": data_cfg["model_name"],
        "max_length": max_length,
        "loss": args.loss,
        "group": args.group,
        "seed": int(data_cfg["seed"]),
        "test_size": float(data_cfg["test_size"]),
        "valid_size": float(data_cfg["valid_size"]),
        "max_samples": data_cfg.get("max_samples"),
    }

    if args.loss == "ce":
        output_dir = args.output_dir or str(run_dir("baseline"))
        start("baseline", {"data": data_cfg, "train": cfg})
        try:
            CETrainer(
                model, tokenizer, device, cfg, output_dir, meta
            ).fit(train_loader, valid_loader)
        finally:
            finish()
        return

    output_dir = args.output_dir or str(run_dir("cl", args.group))
    start(
        f"cl-{args.group}",
        {"data": data_cfg, "train": cfg, "group": args.group},
    )
    try:
        pair_loader = make_loader(
            ContrastiveDataset(
                train_frame,
                args.group,
                tokenizer,
                max_length,
                float(data_cfg["identity_threshold"]),
            ),
            batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        ContrastiveTrainer(
            model, tokenizer, device, cfg, output_dir, meta
        ).fit(pair_loader, valid_loader, train_loader)
    finally:
        finish()


if __name__ == "__main__":
    main()
