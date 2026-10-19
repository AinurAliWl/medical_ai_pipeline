"""Collect small experiment reports for Git without copying datasets or weights.

Run from the project root: python prepare_publish.py
Uses only the Python standard library; does not train models or run Git commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


CLASSIFIERS = (
    "mri_resnet18_seed42",
    "mri_resnet50_seed42",
    "nlp_lstm_seed42",
    "nlp_biobert_seed42",
)
TESTED = CLASSIFIERS[1:]
EXTRA_FILES = (
    ("gan_seed42", "training_summary.json"),
    ("gan_seed42", "sample_audit.json"),
    ("gan_seed42", "nearest_training_neighbors.csv"),
    ("gan_seed42", "nearest_training_neighbors.png"),
    ("gan_seed42", "fixed_samples_epoch_030.png"),
    ("benchmark_resnet50_seed42", "benchmark.json"),
    ("benchmark_resnet50_seed42", "comparison.csv"),
)
IGNORE_PATTERNS = (
    ".venv/", ".venv*/", "verify-env/", "__pycache__/", "*.py[cod]", "*.egg-info/",
    ".pytest_cache/", ".ruff_cache/", ".ipynb_checkpoints/", ".env", ".env.*",
    "kaggle.json", "data/", "artifacts/", "*.zip", "*.pt", "*.pth", "*.bin", "*.safetensors",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(project_root):
    root = Path(project_root).resolve()
    if not (root / "pyproject.toml").is_file() or not (root / "src/medical_ai").is_dir():
        raise ValueError("Run this command from the medical_ai_pipeline project root.")
    selected = [(run, file) for run in CLASSIFIERS for file in ("validation_metrics.json", "history.csv")]
    selected += [(run, "evaluation/" + file) for run in TESTED for file in (
        "test_metrics.json", "test_confusion_matrix.png",
    )]
    selected += list(EXTRA_FILES)
    sources = [(root / "artifacts" / run / file, Path(run) / file) for run, file in selected]
    missing = [str(relative) for source, relative in sources if not source.is_file()]
    if missing:
        raise ValueError("Missing artifacts; no files changed:\n" + "\n".join(missing))
    for source, _ in sources:
        if source.stat().st_size > 10 * 1024 * 1024:
            raise ValueError(f"Refusing an unexpected report larger than 10 MiB: {source.name}")

    validations = {run: read_json(root / "artifacts" / run / "validation_metrics.json") for run in CLASSIFIERS}
    evaluations = {run: read_json(root / "artifacts" / run / "evaluation/test_metrics.json") for run in TESTED}
    for run, report in evaluations.items():
        if report["split"] != "test" or report["checkpoint_sha256"] != validations[run]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint/split mismatch in {run}; no files changed.")
    if evaluations["nlp_lstm_seed42"]["splits_sha256"] != evaluations["nlp_biobert_seed42"]["splits_sha256"]:
        raise ValueError("NLP test manifests differ; no files changed.")

    destination = root / "results/reproduced_seed42"
    index = []
    for source, relative in sources:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        index.append({
            "file": relative.as_posix(),
            "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
    (destination / "files.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Reproduced experiments: seed 42", "",
        "Reports below are copied from completed local runs; no training was performed during export.", "",
        "| Run | Selected epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run, report in validations.items():
        val = report["val"]
        test = evaluations.get(run, {}).get("metrics")
        test_columns = f"{test['accuracy']:.2%} | {test['macro_f1']:.4f}" if test else "Not evaluated | Not evaluated"
        lines.append(
            f"| [{run}]({run}/validation_metrics.json) | {report['checkpoint_epoch']} | "
            f"{val['accuracy']:.2%} | {val['macro_f1']:.4f} | {test_columns} |"
        )
    lines += [
        "", "Test reports are under each tested run's `evaluation/` directory.", "",
        "## GAN", "",
        "[Training summary](gan_seed42/training_summary.json) and [sample audit](gan_seed42/sample_audit.json).", "",
        "![Fixed-noise samples after epoch 30](gan_seed42/fixed_samples_epoch_030.png)", "",
        "![Generated samples and nearest training images](gan_seed42/nearest_training_neighbors.png)", "",
        "This small pooled-RGB audit does not establish anatomical validity, privacy, or augmentation utility.", "",
        "## Execution benchmark", "",
        "[Original benchmark report](benchmark_resnet50_seed42/benchmark.json) and "
        "[comparison table](benchmark_resnet50_seed42/comparison.csv).", "",
        "These are the original measurements; enabling CUDA afterward does not change the recorded CPU report.", "",
        "`files.json` records copied-file checksums. Weights, dataset manifests, and sentence-level predictions "
        "are excluded. See the project README for the experimental protocol and limitations.", "",
    ]
    (destination / "README.md").write_text("\n".join(lines), encoding="utf-8")

    ignore = root / ".gitignore"
    previous = ignore.read_text(encoding="utf-8-sig") if ignore.exists() else ""
    existing = set(previous.splitlines())
    additions = [pattern for pattern in IGNORE_PATTERNS if pattern not in existing]
    if additions:
        separator = "\n" if previous and not previous.endswith("\n") else ""
        ignore.write_text(previous + separator + "\n# Local environments, data and model weights\n" +
                          "\n".join(additions) + "\n", encoding="utf-8")

    record = root / "docs/LOCAL_VALIDATION_2026_10_19.md"
    record.parent.mkdir(exist_ok=True)
    record.write_text(
        "# Reported local verification: 2026-10-19\n\n"
        "Source: terminal output supplied by the project owner.\n\n"
        "Environment: Windows 11, Python 3.13.1, PyTorch 2.14.1+cu126, "
        "torchvision 0.29.1+cu126; NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB.\n\n"
        "- Ruff: all checks passed.\n"
        "- Full pytest suite after the Windows/CUDA fixes: **23 passed, 6 warnings in 20.51 seconds**.\n"
        "- pip check: **No broken requirements found**.\n\n"
        "The warnings concern deprecated TorchScript APIs and the Starlette/httpx test client. "
        "The suite uses small fixtures; real-data performance is documented separately in "
        "[the exported reports](../results/reproduced_seed42/README.md).\n\n"
        "This export script records the supplied verification result; it does not execute pytest or pip check.\n",
        encoding="utf-8",
    )
    print(f"Copied {len(sources)} report/image files into results/reproduced_seed42.")
    print("Updated .gitignore and docs/LOCAL_VALIDATION_2026_10_19.md.")
    print("No weights/datasets copied; no training or Git commands executed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        prepare(args.project_root)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
