"""Classification training, evaluation, inference and gradient inspection."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from .common import (
    complete_run,
    device_for,
    require_complete_run,
    seed_everything,
    sha256_file,
    start_run,
    write_json,
)
from .data import MRI_CLASSES, NLP_CLASSES, load_mri_manifest, load_pubmed_manifest
from .models import BiLSTM, ImageDataset, TextDataset, WordTokenizer, image_transforms, make_resnet
from .training import evaluate_loader, fit_classifier, forward_batch


def make_loader(dataset, batch_size: int, shuffle: bool = False, seed: int = 42) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def copy_manifest(source: str | Path, out: Path) -> None:
    source = Path(source)
    shutil.copyfile(source, out / "splits.csv")
    if source.with_suffix(".json").is_file():
        shutil.copyfile(source.with_suffix(".json"), out / "split_report.json")


def train_mri(
    data_dir,
    splits,
    out,
    model_name="resnet50",
    seed=42,
    epochs=5,
    batch_size=32,
    dropout=0.5,
    lr=1e-4,
    weight_decay=1e-4,
    image_size=224,
    pretrained=True,
    patience=3,
    device="auto",
) -> dict:
    if image_size < 64:
        raise ValueError("Use image_size >= 64 to support singleton training batches with ResNet BatchNorm.")
    seed_everything(seed)
    target = device_for(device)
    frame = load_mri_manifest(data_dir, splits)
    config = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "image_size": image_size,
        "pretrained": pretrained,
        "patience": patience,
    }
    model = make_resnet(model_name, len(MRI_CLASSES), dropout, pretrained)
    output = start_run(
        out,
        {
            "task": "mri",
            "model": model_name,
            "classes": MRI_CLASSES,
            "config": config,
            "splits_sha256": sha256_file(splits),
            "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
        },
    )
    copy_manifest(splits, output)
    parts = {split: frame[frame["split"] == split] for split in ["train", "val"]}
    train = make_loader(ImageDataset(parts["train"], data_dir, True, image_size), batch_size, True, seed)
    train_eval = make_loader(ImageDataset(parts["train"], data_dir, False, image_size), batch_size)
    val = make_loader(ImageDataset(parts["val"], data_dir, False, image_size), batch_size)
    report = fit_classifier(
        model, train, train_eval, val, MRI_CLASSES, target, output, epochs, patience, lr, weight_decay
    )
    complete_run(output, {"checkpoint_sha256": report["checkpoint_sha256"]})
    return report


def train_nlp(
    splits,
    out,
    model_name="lstm",
    seed=42,
    epochs=5,
    batch_size=32,
    dropout=0.3,
    lr=None,
    weight_decay=0.001,
    max_length=128,
    vocab_size=8000,
    patience=3,
    device="auto",
    model_revision="main",
) -> dict:
    seed_everything(seed)
    target = device_for(device)
    frame = load_pubmed_manifest(splits)
    train_frame = frame[frame["split"] == "train"]
    val_frame = frame[frame["split"] == "val"]
    transformer = model_name == "biobert"
    if model_name not in {"lstm", "biobert"}:
        raise ValueError(f"Unknown NLP model: {model_name}")
    lr = lr if lr is not None else (2e-5 if transformer else 1e-3)
    config = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_length": max_length,
        "vocab_size": vocab_size,
        "embed_dim": 128,
        "hidden_dim": 256,
        "patience": patience,
    }
    if transformer:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        config["pretrained_model"] = "dmis-lab/biobert-base-cased-v1.2"
        config["requested_revision"] = model_revision
        tokenizer = AutoTokenizer.from_pretrained(config["pretrained_model"], revision=model_revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            config["pretrained_model"],
            revision=model_revision,
            num_labels=len(NLP_CLASSES),
            id2label=dict(enumerate(NLP_CLASSES)),
            label2id={label: i for i, label in enumerate(NLP_CLASSES)},
        )
        config["resolved_revision"] = getattr(model.config, "_commit_hash", None)
        # This flag describes the separately configured BiLSTM experiment only.
        config.pop("dropout")
    else:
        tokenizer = WordTokenizer(vocab_size)
        tokenizer.fit(train_frame["text"])
        config["vocab_size"] = len(tokenizer.word2idx)
        model = BiLSTM(
            config["vocab_size"], len(NLP_CLASSES), config["embed_dim"], config["hidden_dim"], dropout
        )
    output = start_run(
        out,
        {
            "task": "nlp",
            "model": model_name,
            "classes": NLP_CLASSES,
            "config": config,
            "splits_sha256": sha256_file(splits),
            "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
        },
    )
    copy_manifest(splits, output)
    if transformer:
        tokenizer.save_pretrained(output / "tokenizer")
        model.config.save_pretrained(output / "hf_config")
    else:
        tokenizer.save(output / "tokenizer.json")
    train_data = TextDataset(train_frame, tokenizer, max_length, transformer)
    val_data = TextDataset(val_frame, tokenizer, max_length, transformer)
    report = fit_classifier(
        model,
        make_loader(train_data, batch_size, True, seed),
        make_loader(train_data, batch_size),
        make_loader(val_data, batch_size),
        NLP_CLASSES,
        target,
        output,
        epochs,
        patience,
        lr,
        weight_decay,
    )
    complete_run(output, {"checkpoint_sha256": report["checkpoint_sha256"]})
    return report


def load_classifier(run_dir, device="cpu"):
    run_dir = Path(run_dir)
    meta = require_complete_run(run_dir)
    if meta["task"] not in {"mri", "nlp"}:
        raise ValueError("Expected an MRI or NLP classifier bundle.")
    if sha256_file(run_dir / "best.pt") != meta["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum does not match run metadata.")
    config, tokenizer = meta["config"], None
    if meta["task"] == "mri":
        model = make_resnet(meta["model"], len(meta["classes"]), config["dropout"], pretrained=False)
    elif meta["model"] == "lstm":
        tokenizer = WordTokenizer.load(run_dir / "tokenizer.json")
        if len(tokenizer.word2idx) != config["vocab_size"]:
            raise ValueError("Tokenizer vocabulary does not match checkpoint configuration.")
        model = BiLSTM(
            config["vocab_size"],
            len(meta["classes"]),
            config["embed_dim"],
            config["hidden_dim"],
            config["dropout"],
        )
    else:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer", local_files_only=True)
        hf_config = AutoConfig.from_pretrained(run_dir / "hf_config", local_files_only=True)
        model = AutoModelForSequenceClassification.from_config(hf_config)
    target = device_for(device)
    checkpoint = torch.load(run_dir / "best.pt", map_location=target, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(target).eval(), meta, tokenizer, target


def dataset_for_run(run_dir, meta, tokenizer, split, data_dir=None):
    manifest = Path(run_dir) / "splits.csv"
    if sha256_file(manifest) != meta["splits_sha256"]:
        raise ValueError("Split manifest changed after training.")
    if meta["task"] == "mri":
        if data_dir is None:
            raise ValueError("MRI evaluation requires --data-dir.")
        frame = load_mri_manifest(data_dir, manifest)
        part = frame[frame["split"] == split].reset_index(drop=True)
        return ImageDataset(part, data_dir, False, meta["config"]["image_size"]), part
    frame = load_pubmed_manifest(manifest)
    part = frame[frame["split"] == split].reset_index(drop=True)
    return TextDataset(part, tokenizer, meta["config"]["max_length"], meta["model"] == "biobert"), part


def evaluate_run(run_dir, data_dir=None, split="test", batch_size=32, device="auto") -> dict:
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test.")
    model, meta, tokenizer, target = load_classifier(run_dir, device)
    dataset, frame = dataset_for_run(run_dir, meta, tokenizer, split, data_dir)
    metrics, raw = evaluate_loader(model, make_loader(dataset, batch_size), target, meta["classes"])
    report = {
        "split": split,
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "splits_sha256": meta["splits_sha256"],
        "metrics": metrics,
    }
    output = Path(run_dir) / "evaluation"
    output.mkdir(exist_ok=True)
    write_json(output / f"{split}_metrics.json", report)
    identifier = "relative_path" if meta["task"] == "mri" else "sample_id"
    predictions = pd.DataFrame(
        {
            "sample_id": frame.iloc[raw["row_ids"]][identifier].tolist(),
            "true_label": [meta["classes"][i] for i in raw["labels"]],
            "predicted_label": [meta["classes"][i] for i in raw["predictions"]],
        }
    )
    for i, label in enumerate(meta["classes"]):
        predictions[f"score_{label}"] = [row[i] for row in raw["probabilities"]]
    predictions.to_csv(output / f"{split}_predictions.csv", index=False)
    errors = predictions[predictions["true_label"] != predictions["predicted_label"]].copy()
    if meta["task"] == "mri":
        errors["tumor_predicted_as_notumor"] = (errors["true_label"] != "notumor") & (
            errors["predicted_label"] == "notumor"
        )
    errors.to_csv(output / f"{split}_errors.csv", index=False)
    plot_confusion(metrics["confusion_matrix"], meta["classes"], output / f"{split}_confusion_matrix.png")
    return report


def plot_confusion(matrix, classes, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted label",
        ylabel="True label",
    )
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


class ImagePredictor:
    def __init__(self, run_dir, device="cpu"):
        self.model, self.meta, _, self.device = load_classifier(run_dir, device)
        if self.meta["task"] != "mri":
            raise ValueError("Image inference requires an MRI classifier bundle.")
        self.transform = image_transforms(False, self.meta["config"]["image_size"])

    def predict(self, image: Image.Image) -> dict:
        tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = self.model(tensor).softmax(1)[0].cpu().tolist()
        classes = self.meta["classes"]
        return {
            "label": classes[max(range(len(classes)), key=probabilities.__getitem__)],
            "scores": dict(zip(classes, probabilities)),
            "model_id": self.meta["checkpoint_sha256"][:12],
            "scope": "research_demo",
        }


def predict_text(run_dir, text, device="cpu") -> dict:
    if not text.strip():
        raise ValueError("Provide a nonempty text.")
    model, meta, tokenizer, target = load_classifier(run_dir, device)
    if meta["task"] != "nlp":
        raise ValueError("Text inference requires an NLP bundle.")
    if meta["model"] == "lstm":
        ids, length = tokenizer.encode(text, meta["config"]["max_length"])
        inputs = {"input_ids": torch.tensor([ids], device=target), "lengths": torch.tensor([length])}
    else:
        inputs = {
            key: value.to(target)
            for key, value in tokenizer(
                text, truncation=True, max_length=meta["config"]["max_length"], return_tensors="pt"
            ).items()
        }
    with torch.inference_mode():
        output = model(**inputs)
        logits = output.logits if hasattr(output, "logits") else output
        scores = logits.softmax(1)[0].cpu().tolist()
    return {
        "label": meta["classes"][max(range(len(scores)), key=scores.__getitem__)],
        "scores": dict(zip(meta["classes"], scores)),
        "scope": "research_demo",
    }


def inspect_gradients(run_dir, batches=5, batch_size=16, device="auto") -> dict:
    if batches < 1:
        raise ValueError("batches must be positive.")
    model, meta, tokenizer, target = load_classifier(run_dir, device)
    if meta["model"] != "lstm":
        raise ValueError("This gradient inspection is implemented for the BiLSTM baseline.")
    dataset, _ = dataset_for_run(run_dir, meta, tokenizer, "train")
    rows = []
    # Loading a classifier sets eval mode. cuDNN RNN backward requires a training-mode forward.
    # This measures training-mode gradients (including dropout), without an optimizer step.
    model.train()
    try:
        for index, batch in enumerate(make_loader(dataset, batch_size)):
            if index >= batches:
                break
            model.zero_grad(set_to_none=True)
            logits, labels = forward_batch(model, batch, target)
            torch.nn.functional.cross_entropy(logits, labels).backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    norm = parameter.grad.detach().norm().item()
                    rows.append(
                        {
                            "batch": index,
                            "parameter": name,
                            "gradient_l2": norm,
                            "gradient_rms": norm / math.sqrt(parameter.numel()),
                        }
                    )
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(run_dir) / "gradient_norms.csv", index=False)
    return {
        "batches": int(frame["batch"].nunique()),
        "mode": "train; dropout enabled; no optimizer step",
        "interpretation": "Descriptive parameter-gradient statistics; no automatic vanishing-gradient diagnosis.",
    }
