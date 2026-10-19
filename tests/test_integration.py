from io import BytesIO

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.metrics import accuracy_score

from medical_ai.api import create_app
from medical_ai.benchmark import benchmark_run
from medical_ai.common import read_json
from medical_ai.gan import audit_gan, train_gan
from medical_ai.workflows import evaluate_run


def test_test_metrics_match_saved_predictions(trained_mri):
    data, run = trained_mri
    result = evaluate_run(run, data, split="test", batch_size=4, device="cpu")
    predictions = pd.read_csv(run / "evaluation/test_predictions.csv")
    measured = accuracy_score(predictions.true_label, predictions.predicted_label)
    assert result["metrics"]["samples"] == 8
    assert result["metrics"]["accuracy"] == pytest.approx(measured)
    assert (run / "evaluation/test_confusion_matrix.png").is_file()
    assert read_json(run / "validation_metrics.json")["test_evaluated"] is False


def test_api_readiness_and_prediction(trained_mri):
    data, run = trained_mri
    with TestClient(create_app(run)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        raw = (data / "Testing/glioma/0.png").read_bytes()
        response = client.post("/predict", files={"file": ("image.png", raw, "image/png")})
        assert response.status_code == 200
        assert sum(response.json()["scores"].values()) == pytest.approx(1.0)
        assert response.json()["scope"] == "research_demo"
        assert (
            client.post("/predict", files={"file": ("broken.png", b"not an image", "image/png")}).status_code
            == 422
        )


def test_api_does_not_predict_without_a_bundle(monkeypatch):
    monkeypatch.delenv("MODEL_RUN_DIR", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        buffer = BytesIO()
        Image.new("RGB", (32, 32)).save(buffer, format="PNG")
        assert (
            client.post("/predict", files={"file": ("image.png", buffer.getvalue(), "image/png")}).status_code
            == 503
        )


def test_benchmark_recomputes_metrics_for_both_formats(trained_mri, tmp_path, monkeypatch):
    data, run = trained_mri
    output = tmp_path / "benchmark_проверка"
    original_save = torch.jit.save
    saved = []

    def save_to_stream(model, destination, **kwargs):
        # The C++ path overload can fail on Windows Unicode paths even when the directory exists.
        assert hasattr(destination, "write")
        original_save(model, destination, **kwargs)
        saved.append(destination.name)

    monkeypatch.setattr(torch.jit, "save", save_to_stream)
    report = benchmark_run(run, data, output, repeats=2, warmup=0, threads=2)
    cpu_rows = [row for row in report["results"] if row["device"] == "cpu"]
    assert {row["format"] for row in cpu_rows} == {"eager", "torchscript"}
    assert all(row["prediction_agreement_with_eager"] == 1 for row in cpu_rows)
    assert all(row["median_batch_ms"] > 0 for row in cpu_rows)
    assert cpu_rows[0]["accuracy"] == cpu_rows[1]["accuracy"]
    assert len(saved) == sum(row["format"] == "torchscript" for row in report["results"])
    with (output / "model_cpu_torchscript.pt").open("rb") as handle:
        restored = torch.jit.load(handle, map_location="cpu").eval()
    with torch.inference_mode():
        assert restored(torch.zeros(1, 3, 64, 64)).shape == (1, 4)


def test_gan_trains_only_on_train_split_and_can_be_audited(mri_manifest, tmp_path):
    data, splits = mri_manifest
    run = tmp_path / "gan"
    report = train_gan(data, splits, run, epochs=1, batch_size=4, max_images=4, latent_dim=8, device="cpu")
    selected = pd.read_csv(run / "gan_train.csv")
    assert set(selected.split) == {"train"}
    assert len(selected.label.unique()) == 4
    assert not report["quality_evaluated"]
    audit = audit_gan(run, data, samples=2, device="cpu")
    assert audit["generated_samples"] == 2
    assert (run / "nearest_training_neighbors.png").is_file()
