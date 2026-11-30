"""Trainer for cross-entropy plus class-conditional subgroup distance.

Epoch centroids are estimated on the train split and detached. They are
not a paired sample. Checkpoint selection uses the same pairwise distance
on a validation centroid sample. Validation cross-entropy and FPR_gap are
logged. The test split is not loaded into a training loop.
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
from eval.metrics import evaluate_predictions
from tools.runtime import get_device, load_json, run_dir, set_seed
from tools.wandb_log import finish, log_valid, note_batch, start
from train.centroids import centroid_spread, estimate_centroids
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
from train.ours_loss import ours_objective


def _valid_extra(gap, spread):
    extra = {}
    if gap is not None:
        extra["valid_FPR_gap"] = float(gap)
    if spread is not None:
        extra["valid_spread"] = float(spread)
    return extra


def make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


class OursTrainer:
    def __init__(
        self,
        model,
        tokenizer,
        device,
        cfg,
        output_dir,
        meta,
        data_cfg,
        group,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.meta = meta
        self.data_cfg = data_cfg
        self.group = group
        self.beta = float(cfg["beta"])
        self.fp16 = bool(cfg.get("fp16", False))

    def fit(
        self,
        train_frame,
        valid_frame,
        train_loader,
        valid_loader,
        direction_loader,
    ):
        self.valid_frame = valid_frame
        epochs = int(self.cfg["epochs"])
        grad_accum = int(self.cfg.get("grad_accum", 1))
        max_grad_norm = float(self.cfg["max_grad_norm"])
        steps = optimizer_steps(len(train_loader), grad_accum, epochs)
        optimizer, scheduler = build_optimizer(
            self.model,
            lr=float(self.cfg["lr"]),
            weight_decay=float(self.cfg["weight_decay"]),
            num_training_steps=steps,
            warmup_ratio=float(self.cfg["warmup_ratio"]),
        )
        scaler = make_scaler(self.fp16)
        best_spread = math.inf
        best_loss = math.inf
        best_state = None
        self._window = []

        for epoch in range(1, epochs + 1):
            centroids = self._centroids(train_frame)
            self._log_direction(direction_loader, epoch, epochs)
            train_stats = self._train_epoch(
                train_loader,
                optimizer,
                scheduler,
                scaler,
                max_grad_norm,
                grad_accum,
                centroids,
            )
            valid_loss, valid_acc, predictions = evaluate_classification(
                self.model,
                valid_loader,
                self.device,
                fp16=self.fp16,
                return_predictions=True,
            )
            gap = self._fpr_gap(predictions)
            spread = self._validation_spread()
            self._log_epoch(
                epoch, epochs, train_stats, valid_loss, valid_acc, gap, spread
            )
            log_valid(valid_loss, valid_acc, _valid_extra(gap, spread))
            best_spread, best_loss, best_state = self._consider(
                spread, valid_loss, best_spread, best_loss, best_state
            )

        self.model.load_state_dict(best_state)
        save_checkpoint(
            self.model, self.tokenizer, self.output_dir / "best", self.meta
        )
        if best_spread < math.inf:
            print(f"Best validation centroid distance {best_spread:.4f}")
        else:
            print(f"Best validation loss {best_loss:.4f}")

    def _centroids(self, frame):
        return estimate_centroids(
            self.model,
            frame,
            self.group,
            self.tokenizer,
            int(self.data_cfg["max_length"]),
            int(self.cfg["batch_size"]),
            self.device,
            int(self.cfg["direction_samples"]),
            int(self.data_cfg["seed"]),
            self.fp16,
        )

    def _log_direction(self, loader, epoch, epochs):
        raw = toxicity_mean_difference(
            self.model, loader, self.device, int(self.cfg["direction_samples"])
        )
        if raw is None:
            print(f"epoch {epoch}/{epochs}  v_tox unavailable")
            return
        print(
            f"epoch {epoch}/{epochs}  v_tox norm={raw.norm().item():.4f}"
            "  (logged only, not added to the loss)"
        )

    def _fpr_gap(self, predictions):
        if len(predictions) != len(self.valid_frame):
            raise RuntimeError(
                "Validation predictions do not match the validation split."
            )
        report = evaluate_predictions(
            self.valid_frame,
            predictions,
            self.group,
            float(self.data_cfg["identity_threshold"]),
            int(self.data_cfg["fairness_min_count"]),
        )
        fairness = report["fairness"]
        if fairness is None:
            return None
        return fairness["FPR_gap"]

    def _validation_spread(self):
        return centroid_spread(self._centroids(self.valid_frame))

    def _log_epoch(
        self, epoch, epochs, train_stats, valid_loss, valid_acc, gap, spread
    ):
        loss, ce_loss, subgroup, acc = train_stats
        gap_text = "n/a" if gap is None else f"{gap:.4f}"
        spread_text = "n/a" if spread is None else f"{spread:.4f}"
        print(
            f"epoch {epoch}/{epochs}  train_loss={loss:.4f}"
            f"  ce={ce_loss:.4f}  subgroup={subgroup:.4f}  train_acc={acc:.4f}"
            f"  valid_loss={valid_loss:.4f}  valid_acc={valid_acc:.4f}"
            f"  valid_FPR_gap={gap_text}  valid_spread={spread_text}"
        )

    def _consider(self, spread, valid_loss, best_spread, best_loss, best_state):
        if spread is not None:
            better = spread < best_spread
        elif best_spread is math.inf:
            better = valid_loss < best_loss
        else:
            better = False
        if not better:
            return best_spread, best_loss, best_state
        state = {
            key: value.detach().cpu().clone()
            for key, value in self.model.state_dict().items()
        }
        if spread is not None:
            print("  lowest validation centroid distance so far")
            return spread, best_loss, state
        print("  lowest validation loss so far")
        return best_spread, valid_loss, state

    def _train_epoch(
        self,
        loader,
        optimizer,
        scheduler,
        scaler,
        max_grad_norm,
        grad_accum,
        centroids,
    ):
        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_subgroup = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        step = 0
        for batch in tqdm(loader, desc="train ours", leave=False):
            step += 1
            labels = batch["label"].to(self.device)
            weights = batch["weights"].to(self.device)
            with autocast_context(self.fp16):
                logits, embeddings = self.model(
                    batch["input_ids"].to(self.device),
                    batch["attention_mask"].to(self.device),
                    return_embeddings=True,
                )
                loss, ce_loss, subgroup_loss = ours_objective(
                    logits, labels, embeddings, weights, self.beta, centroids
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
            total_subgroup += subgroup_loss.item() * batch_size
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += batch_size
        denom = max(total, 1)
        return (
            total_loss / denom,
            total_ce / denom,
            total_subgroup / denom,
            correct / denom,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train the subgroup-distance toxicity model."
    )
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
    print(
        "Class-conditional centroid penalty"
        f" beta={float(cfg['beta'])} on unit CLS means."
    )
    print(
        "Checkpoint selection uses validation centroid distance. "
        "The test split is not loaded."
    )

    train_frame, valid_frame, test_frame = load_splits(data_cfg)
    print(f"Held-out test rows: {len(test_frame)}")
    del test_frame

    tokenizer = BertTokenizer.from_pretrained(data_cfg["model_name"])
    max_length = int(data_cfg["max_length"])
    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg.get("num_workers", 0))
    train_loader = make_loader(
        WeightedDataset(train_frame, args.group, tokenizer, max_length),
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
    direction_loader = make_loader(
        ToxicityDataset(train_frame, tokenizer, max_length),
        batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    model = ToxicityClassifier(data_cfg["model_name"]).to(device)
    if cfg.get("gradient_checkpointing"):
        model.enable_gradient_checkpointing()

    output_dir = args.output_dir or str(run_dir("ours", args.group))
    meta = {
        "model_name": data_cfg["model_name"],
        "max_length": max_length,
        "loss": "ours",
        "group": args.group,
        "beta": float(cfg["beta"]),
        "centroids": "class_conditional",
        "seed": int(data_cfg["seed"]),
        "test_size": float(data_cfg["test_size"]),
        "valid_size": float(data_cfg["valid_size"]),
        "max_samples": data_cfg.get("max_samples"),
    }
    trainer = OursTrainer(
        model, tokenizer, device, cfg, output_dir, meta, data_cfg, args.group
    )
    start(
        f"ours-{args.group}",
        {"data": data_cfg, "train": cfg, "group": args.group},
    )
    try:
        trainer.fit(
            train_frame,
            valid_frame,
            train_loader,
            valid_loader,
            direction_loader,
        )
    finally:
        finish()


if __name__ == "__main__":
    main()
