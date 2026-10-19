"""Measure execution formats on the same device and recompute validation metrics."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import environment, write_json
from .training import evaluate_loader
from .workflows import dataset_for_run, load_classifier, make_loader


def measure_latency(model, sample, device, warmup=10, repeats=50):
    if warmup < 0 or repeats < 2:
        raise ValueError("warmup must be nonnegative and repeats must be at least 2.")
    model.eval()
    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(repeats):
            start = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000)
    return {
        "median_batch_ms": float(np.median(timings)),
        "p95_batch_ms": float(np.percentile(timings, 95)),
        "median_per_image_ms": float(np.median(timings)) / len(sample),
        "raw_batch_ms": timings,
    }


def benchmark_run(
    run_dir,
    data_dir,
    out,
    split="val",
    batch_size=1,
    repeats=50,
    warmup=10,
    threads=1,
    include_torchscript=True,
) -> dict:
    if split not in {"val", "test"} or threads < 1:
        raise ValueError("Use val/test and a positive thread count.")
    output = Path(out)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Benchmark output directory must be empty.")
    model, meta, tokenizer, _ = load_classifier(run_dir, "cpu")
    if meta["task"] != "mri":
        raise ValueError("The execution-format benchmark is implemented for MRI classifiers.")
    dataset, _ = dataset_for_run(run_dir, meta, tokenizer, split, data_dir)
    sample = next(iter(make_loader(dataset, batch_size)))["image"]
    output.mkdir(parents=True, exist_ok=True)
    rows, measurements = [], []
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            eager = copy.deepcopy(model).to(device).eval()
            formats = [("eager", eager)]
            if include_torchscript:
                # Retained to compare with the original experiment. TorchScript is deprecated in current PyTorch.
                formats.append(("torchscript", torch.jit.script(copy.deepcopy(eager))))
            baseline_predictions = None
            baseline_latency = None
            for name, candidate in formats:
                inputs = sample.to(device)
                metrics, raw = evaluate_loader(
                    candidate, make_loader(dataset, max(batch_size, 16)), device, meta["classes"]
                )
                timings = measure_latency(candidate, inputs, device, warmup, repeats)
                if name == "eager":
                    baseline_predictions = raw["predictions"]
                    baseline_latency = timings["median_batch_ms"]
                agreement = float(np.mean(np.array(raw["predictions"]) == np.array(baseline_predictions)))
                with torch.inference_mode():
                    error = float((candidate(inputs) - eager(inputs)).abs().max().item())
                rows.append(
                    {
                        "format": name,
                        "device": device.type,
                        "batch_size": len(inputs),
                        "median_batch_ms": timings["median_batch_ms"],
                        "p95_batch_ms": timings["p95_batch_ms"],
                        "median_per_image_ms": timings["median_per_image_ms"],
                        "speedup_vs_eager_same_device": baseline_latency / timings["median_batch_ms"],
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "prediction_agreement_with_eager": agreement,
                        "sample_max_abs_logit_difference": error,
                    }
                )
                measurements.append({"format": name, "device": device.type, **timings, "metrics": metrics})
                if name == "torchscript":
                    # Python opens Unicode paths correctly on Windows; keep the path out of the JIT writer.
                    with (output / f"model_{device.type}_torchscript.pt").open("wb") as handle:
                        torch.jit.save(candidate, handle)
    finally:
        torch.set_num_threads(original_threads)
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    report = {
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "split": split,
        "scope": "Model forward pass on preprocessed device-resident tensors; excludes loading, preprocessing and transfer.",
        "cpu_threads": threads,
        "warmup": warmup,
        "repeats": repeats,
        "gpu_measured": torch.cuda.is_available(),
        "environment": environment(),
        "results": rows,
        "measurements": measurements,
    }
    write_json(output / "benchmark.json", report)
    return {key: value for key, value in report.items() if key != "measurements"}
