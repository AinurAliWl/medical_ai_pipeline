"""Command line entry point. Run `medical-ai --help` for available workflows."""

import argparse
import json
from pathlib import Path


def parser_for_cli():
    parser = argparse.ArgumentParser(description="Medical AI research experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    def runtime(p, batch=32):
        p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        p.add_argument("--batch-size", type=int, default=batch)

    def training(p, epochs):
        p.add_argument("--splits", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--epochs", type=int, default=epochs)

    p = commands.add_parser("prepare-mri", help="Create deduplicated MRI train/val/test manifests")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--patients-csv", type=Path)

    p = commands.add_parser("prepare-pubmed", help="Read PubMed train/dev/test TXT or CSV files")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-abstracts", type=int)
    p.add_argument("--max-val-abstracts", type=int)

    p = commands.add_parser("train-mri", help="Fine-tune one MRI classifier and restore the best checkpoint")
    training(p, 5)
    runtime(p)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--model", dest="model_name", choices=["resnet18", "resnet50"], default="resnet50")
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")

    p = commands.add_parser("train-nlp", help="Train BiLSTM or fine-tune BioBERT on the same saved splits")
    training(p, 5)
    runtime(p)
    p.add_argument("--model", dest="model_name", choices=["lstm", "biobert"], default="lstm")
    p.add_argument("--dropout", type=float, default=0.3, help="BiLSTM only; BioBERT uses its own config")
    p.add_argument("--lr", type=float, help="Default: 0.001 for BiLSTM, 0.00002 for BioBERT")
    p.add_argument("--weight-decay", type=float, default=0.001)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument(
        "--model-revision", default="main", help="Hugging Face revision; resolved commit is recorded"
    )

    p = commands.add_parser("evaluate", help="Evaluate a selected checkpoint on val or held-out test")
    p.add_argument("--run", dest="run_dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="test")
    runtime(p)

    p = commands.add_parser("predict-image", help="Classify one image using a complete MRI run bundle")
    p.add_argument("--run", dest="run_dir", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")

    p = commands.add_parser("predict-text", help="Classify a sentence using a complete NLP run bundle")
    p.add_argument("--run", dest="run_dir", type=Path, required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")

    p = commands.add_parser("benchmark", help="Compare execution formats separately on CPU and available GPU")
    p.add_argument("--run", dest="run_dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--no-torchscript", dest="include_torchscript", action="store_false")

    p = commands.add_parser("train-gan", help="Train an unconditional 64x64 GAN on train images only")
    training(p, 30)
    runtime(p, 64)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--max-images", type=int, default=3000)
    p.add_argument("--latent-dim", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--noise-std", type=float, default=0.05)

    p = commands.add_parser("audit-gan", help="Inspect generated diversity and nearest training neighbors")
    p.add_argument("--run", dest="run_dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    p = commands.add_parser(
        "gradients", help="Record all BiLSTM parameter gradients without a fixed diagnosis"
    )
    p.add_argument("--run", dest="run_dir", type=Path, required=True)
    p.add_argument("--batches", type=int, default=5)
    runtime(p, 16)

    p = commands.add_parser(
        "compare-runs", help="Compare validation results from complete compatible run bundles"
    )
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    return parser


def compare_runs(runs, out):
    import pandas as pd
    from .common import read_json, require_complete_run, sha256_file

    rows, reference = [], None
    for run in runs:
        meta = require_complete_run(run)
        if meta["task"] not in {"mri", "nlp"}:
            raise ValueError("compare-runs accepts classification runs only.")
        identity = (meta["task"], meta["splits_sha256"], tuple(meta["classes"]))
        if reference is not None and identity != reference:
            raise ValueError("Runs must share the same task, class order and exact split manifest.")
        reference = identity
        report = read_json(run / "validation_metrics.json")
        if (
            sha256_file(run / "best.pt") != meta["checkpoint_sha256"]
            or report["checkpoint_sha256"] != meta["checkpoint_sha256"]
            or sha256_file(run / "splits.csv") != meta["splits_sha256"]
        ):
            raise ValueError("Metrics/checkpoint checksum mismatch.")
        rows.append(
            {
                "run": str(run),
                "model": meta["model"],
                "seed": meta["config"]["seed"],
                "best_epoch": report["checkpoint_epoch"],
                "train_eval_accuracy": report["train_eval"]["accuracy"],
                "val_accuracy": report["val"]["accuracy"],
                "val_macro_f1": report["val"]["macro_f1"],
                "dropout": meta["config"].get("dropout"),
                "weight_decay": meta["config"]["weight_decay"],
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return {
        "runs": len(rows),
        "comparison": str(out),
        "note": "Matched data splits do not isolate architecture, initialization or regularization effects.",
    }


def main(argv=None):
    parser = parser_for_cli()
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    from . import benchmark, data, gan, workflows

    functions = {
        "prepare-mri": data.prepare_mri,
        "prepare-pubmed": data.prepare_pubmed,
        "train-mri": workflows.train_mri,
        "train-nlp": workflows.train_nlp,
        "evaluate": workflows.evaluate_run,
        "predict-text": workflows.predict_text,
        "benchmark": benchmark.benchmark_run,
        "train-gan": gan.train_gan,
        "audit-gan": gan.audit_gan,
        "gradients": workflows.inspect_gradients,
        "compare-runs": compare_runs,
    }
    if command.startswith("prepare-"):
        options["output"] = options.pop("out")
    try:
        if command == "predict-image":
            from PIL import Image

            path = options.pop("image")
            predictor = workflows.ImagePredictor(**options)
            with Image.open(path) as image:
                result = predictor.predict(image)
        else:
            result = functions[command](**options)
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
