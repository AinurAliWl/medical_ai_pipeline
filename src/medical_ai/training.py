"""Shared classification loop. Selection uses validation only; test stays held out."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .common import sha256_file, write_json


def forward_batch(model, batch: dict, device: torch.device):
    labels = batch["labels"].to(device)
    if "image" in batch:
        logits = model(batch["image"].to(device))
    else:
        inputs = {
            key: (value if key == "lengths" else value.to(device))
            for key, value in batch.items()
            if key not in {"labels", "row_id"}
        }
        output = model(**inputs)
        logits = output.logits if hasattr(output, "logits") else output
    return logits, labels


def classification_metrics(labels, predictions, classes: list[str]) -> dict:
    if len(labels) == 0 or len(labels) != len(predictions):
        raise ValueError("Evaluation requires nonempty labels and equally sized predictions.")
    indices = list(range(len(classes)))
    return {
        "samples": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=indices, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(labels, predictions, labels=indices, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            labels, predictions, labels=indices, target_names=classes, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=indices).tolist(),
    }


def evaluate_loader(model, loader: DataLoader, device: torch.device, classes: list[str]) -> tuple[dict, dict]:
    model.eval()
    labels, predictions, probabilities, row_ids = [], [], [], []
    total_loss = 0.0
    with torch.inference_mode():
        for batch in loader:
            logits, target = forward_batch(model, batch, device)
            total_loss += nn.functional.cross_entropy(logits, target, reduction="sum").item()
            labels.extend(target.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(logits.softmax(dim=1).cpu().tolist())
            row_ids.extend(batch["row_id"].tolist())
    metrics = classification_metrics(labels, predictions, classes)
    metrics["loss"] = total_loss / len(labels)
    return metrics, {
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "row_ids": row_ids,
    }


class BestCheckpoint:
    def __init__(self, path: Path):
        self.path, self.best_score, self.best_epoch = Path(path), -float("inf"), None

    def update(self, model, score: float, epoch: int) -> bool:
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation score.")
        if score <= self.best_score:
            return False
        temporary = self.path.with_suffix(".tmp")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "selection_metric": "val_macro_f1",
                "selection_score": score,
            },
            temporary,
        )
        temporary.replace(self.path)
        self.best_score, self.best_epoch = score, epoch
        return True

    def restore(self, model, device: torch.device) -> dict:
        checkpoint = torch.load(self.path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint


def fit_classifier(
    model,
    train_loader,
    train_eval_loader,
    val_loader,
    classes: list[str],
    device: torch.device,
    out: Path,
    epochs: int = 5,
    patience: int = 3,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> dict:
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive.")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    best = BestCheckpoint(out / "best.pt")
    history, stale_epochs = [], 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        loss_sum, correct, count = 0.0, 0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, labels = forward_batch(model, batch, device)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Training produced a nonfinite loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            count += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
        val, _ = evaluate_loader(model, val_loader, device, classes)
        improved = best.update(model, val["macro_f1"], epoch)
        stale_epochs = 0 if improved else stale_epochs + 1
        history.append(
            {
                "epoch": epoch,
                "train_loss_online": loss_sum / count,
                "train_accuracy_online": correct / count,
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - start,
            }
        )
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(
            f"epoch={epoch} train_loss={loss_sum / count:.4f} val_loss={val['loss']:.4f} "
            f"val_acc={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f}",
            flush=True,
        )
        scheduler.step(val["loss"])
        if stale_epochs >= patience:
            break
    checkpoint = best.restore(model, device)
    # Same frozen checkpoint, eval mode and deterministic preprocessing on both splits.
    train_metrics, _ = evaluate_loader(model, train_eval_loader, device, classes)
    val_metrics, _ = evaluate_loader(model, val_loader, device, classes)
    report = {
        "checkpoint_epoch": checkpoint["epoch"],
        "selection_metric": "val_macro_f1",
        "checkpoint_sha256": sha256_file(out / "best.pt"),
        "train_eval": train_metrics,
        "val": val_metrics,
        "train_val_accuracy_gap": train_metrics["accuracy"] - val_metrics["accuracy"],
        "test_evaluated": False,
    }
    write_json(out / "validation_metrics.json", report)
    plot_history(out / "history.csv", out / "training_curves.png")
    return report


def plot_history(csv_path: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss_online"], label="Train (online)")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation")
    axes[1].plot(history["epoch"], history["train_accuracy_online"], label="Train (online)")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Validation")
    for ax, ylabel in zip(axes, ["Cross entropy", "Accuracy"]):
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)
