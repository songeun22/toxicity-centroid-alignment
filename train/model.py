"""Shared BERT toxicity classifier and checkpoint IO."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.cuda.amp import autocast as cuda_autocast
from torch.optim import AdamW
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup


class ToxicityClassifier(nn.Module):
    def __init__(self, model_name="bert-base-uncased", num_labels=2, dropout=0.1):
        super().__init__()
        self.model_name = model_name
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, return_embeddings=False):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls_embedding))
        if return_embeddings:
            return logits, cls_embedding
        return logits

    def enable_gradient_checkpointing(self):
        self.bert.gradient_checkpointing_enable()


def autocast_context(fp16):
    if fp16 and torch.cuda.is_available():
        return cuda_autocast()
    return nullcontext()


def make_scaler(fp16):
    return GradScaler(enabled=bool(fp16 and torch.cuda.is_available()))


def build_optimizer(model, lr, weight_decay, num_training_steps, warmup_ratio):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_steps = int(num_training_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(num_training_steps, 1),
    )
    return optimizer, scheduler


def optimizer_steps(n_batches, grad_accum, epochs):
    if n_batches < 1:
        raise ValueError("Training loader is empty.")
    per_epoch = (n_batches + grad_accum - 1) // grad_accum
    return per_epoch * epochs


def optimizer_step(
    loss,
    model,
    optimizer,
    scheduler,
    scaler,
    max_grad_norm,
    step,
    grad_accum,
    n_batches,
):
    """Backward every batch. Step every grad_accum batches, and on the last.

    Returns (grad_norm, lr) when the optimizer steps. grad_norm is the
    global L2 before the step. lr is the rate that step used.
    """
    scaler.scale(loss).backward()
    if step % grad_accum != 0 and step != n_batches:
        return None
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm
    )
    lr = optimizer.param_groups[0]["lr"]
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    return float(grad_norm), float(lr)


@torch.no_grad()
def evaluate_classification(
    model, loader, device, fp16=False, return_predictions=False
):
    """Mean cross-entropy and accuracy. Does not read a test loader."""
    was_training = model.training
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    predicted = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        with autocast_context(fp16):
            logits = model(input_ids, attention_mask)
            total_loss += criterion(logits, labels).item()
        chosen = logits.argmax(dim=-1)
        correct += (chosen == labels).sum().item()
        total += labels.size(0)
        if return_predictions:
            predicted.append(chosen.detach().cpu())
    if was_training:
        model.train()
    loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    if not return_predictions:
        return loss, accuracy
    if not predicted:
        empty = torch.zeros(0, dtype=torch.long)
        return loss, accuracy, empty.numpy()
    return loss, accuracy, torch.cat(predicted).numpy()


def save_checkpoint(model, tokenizer, path, meta):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    cpu_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(cpu_state, path / "model.pt")
    tokenizer.save_pretrained(path)
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved checkpoint to {path}")


def load_checkpoint(path, device):
    path = Path(path)
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"No meta.json in checkpoint {path}. Train with train/*.py first.")
    meta = json.loads(meta_path.read_text())
    model = ToxicityClassifier(meta["model_name"])
    try:
        state = torch.load(path / "model.pt", map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    tokenizer = BertTokenizer.from_pretrained(path)
    return model, tokenizer, meta
