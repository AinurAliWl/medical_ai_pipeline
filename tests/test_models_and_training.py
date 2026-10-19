import json

import pandas as pd
import pytest
import torch

from medical_ai import workflows
from medical_ai.common import read_json, sha256_file
from medical_ai.models import BiLSTM, Discriminator, Generator, WordTokenizer
from medical_ai.training import BestCheckpoint
from medical_ai.workflows import inspect_gradients, load_classifier, predict_text, train_nlp


def test_lstm_predictions_ignore_extra_right_padding():
    torch.manual_seed(1)
    model = BiLSTM(20, embed_dim=8, hidden_dim=8, dropout=0.0).eval()
    with torch.inference_mode():
        short = model(torch.tensor([[2, 3, 4]]), torch.tensor([3]))
        padded = model(torch.tensor([[2, 3, 4, 0, 0, 0, 0]]), torch.tensor([3]))
    torch.testing.assert_close(short, padded)


def test_tokenizer_survives_save_load(tmp_path):
    tokenizer = WordTokenizer(32)
    tokenizer.fit(["an MRI image", "the study objective"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = WordTokenizer.load(path)
    assert tokenizer.encode("unknown MRI", 8) == restored.encode("unknown MRI", 8)
    assert restored.encode("", 8)[1] == 1


def test_checkpoint_restores_best_epoch_not_last(tmp_path):
    model = torch.nn.Linear(2, 2)
    initial = model.weight.detach().clone()
    best = BestCheckpoint(tmp_path / "best.pt")
    assert best.update(model, 0.8, 1)
    with torch.no_grad():
        model.weight.add_(10)
    assert not best.update(model, 0.6, 2)
    checkpoint = best.restore(model, torch.device("cpu"))
    assert checkpoint["epoch"] == 1
    torch.testing.assert_close(model.weight, initial)


@pytest.mark.parametrize(
    "inspection_device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_nlp_training_bundle_inference_and_measured_history(
    pubmed_manifest, tmp_path, monkeypatch, inspection_device
):
    run = tmp_path / "lstm"
    report = train_nlp(
        pubmed_manifest, run, epochs=1, batch_size=16, max_length=16, vocab_size=64, device="cpu"
    )
    model, meta, tokenizer, _ = load_classifier(run)
    assert meta["status"] == "training_complete"
    assert not report["test_evaluated"]
    history = pd.read_csv(run / "history.csv")
    assert len(history) == 1
    assert history.train_loss_online.gt(0).all()
    result = predict_text(run, "The methods of this study.")
    assert result["label"] in meta["classes"]
    assert sum(result["scores"].values()) == pytest.approx(1.0)
    assert tokenizer.word2idx
    assert model.training is False
    checkpoint_hash = sha256_file(run / "best.pt")
    original_forward = workflows.forward_batch
    inspected = []

    def training_forward(candidate, batch, target):
        assert candidate.training
        assert candidate.lstm.training
        assert target.type == inspection_device
        inspected.append(candidate)
        return original_forward(candidate, batch, target)

    monkeypatch.setattr(workflows, "forward_batch", training_forward)
    inspection = inspect_gradients(run, batches=1, device=inspection_device)
    gradients = pd.read_csv(run / "gradient_norms.csv")
    assert gradients.parameter.str.startswith("lstm.").sum() > 1
    assert torch.isfinite(torch.tensor(gradients[["gradient_l2", "gradient_rms"]].to_numpy())).all()
    assert inspection["batches"] == 1
    assert inspected and all(not candidate.training for candidate in inspected)
    assert all(parameter.grad is None for parameter in inspected[0].parameters())
    assert sha256_file(run / "best.pt") == checkpoint_hash


def test_tiny_transformer_training_and_local_bundle_load(pubmed_manifest, tmp_path, monkeypatch):
    """Exercise the Hugging Face path with a small offline BERT, not downloaded BioBERT weights."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertConfig,
        BertForSequenceClassification,
        BertTokenizerFast,
    )

    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text(
        "\n".join(
            [
                "[PAD]",
                "[UNK]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "the",
                "study",
                "methods",
                "results",
                "background",
                "conclusions",
                "objective",
                "sentence",
                "in",
                "abstract",
                ".",
            ]
        ),
        encoding="utf-8",
    )
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=16,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=5,
        )
    )
    original_tokenizer_loader = AutoTokenizer.from_pretrained

    def tokenizer_loader(path, **kwargs):
        if str(path) == "dmis-lab/biobert-base-cased-v1.2":
            return tokenizer
        return original_tokenizer_loader(path, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(AutoModelForSequenceClassification, "from_pretrained", lambda *a, **k: model)
    run = tmp_path / "tiny_bert"
    train_nlp(
        pubmed_manifest, run, model_name="biobert", epochs=1, batch_size=16, max_length=16, device="cpu"
    )
    result = predict_text(run, "The study methods.")
    assert len(result["scores"]) == 5
    assert sum(result["scores"].values()) == pytest.approx(1.0)


def test_generator_shape_and_discriminator_logits():
    generator = Generator(8).eval()
    discriminator = Discriminator().eval()
    with torch.inference_mode():
        samples = generator(torch.randn(2, 8))
        logits = discriminator(samples)
    assert samples.shape == (2, 3, 64, 64)
    assert samples.min() >= -1 and samples.max() <= 1
    assert logits.shape == (2, 1)
    assert any("weight_orig" in name for name, _ in discriminator.named_parameters())


def test_tampered_checkpoint_is_rejected(trained_mri, tmp_path):
    import shutil

    _, source_run = trained_mri
    run = tmp_path / "tampered"
    shutil.copytree(source_run, run)
    with (run / "best.pt").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_classifier(run)


def test_incomplete_run_is_not_used_for_inference(tmp_path):
    run = tmp_path / "incomplete"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"schema_version": 1, "status": "training_incomplete"}))
    with pytest.raises(ValueError, match="not a complete"):
        load_classifier(run)


def test_final_train_val_metrics_share_checkpoint(trained_mri):
    _, run = trained_mri
    meta = read_json(run / "run.json")
    report = read_json(run / "validation_metrics.json")
    assert report["checkpoint_sha256"] == meta["checkpoint_sha256"]
    assert report["train_eval"]["samples"] > report["val"]["samples"]
