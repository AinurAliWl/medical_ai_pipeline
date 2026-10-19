import numpy as np
import pytest
import torch
from PIL import Image

from medical_ai.data import MRI_CLASSES, NLP_CLASSES, prepare_mri, prepare_pubmed


@pytest.fixture(scope="session", autouse=True)
def bounded_cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def mri_tree(tmp_path):
    root = tmp_path / "mri"
    rng = np.random.default_rng(123)
    for source, count in [("Training", 8), ("Testing", 2)]:
        for label in MRI_CLASSES:
            directory = root / source / label
            directory.mkdir(parents=True)
            for index in range(count):
                image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(image).save(directory / f"{index}.png")
    return root


@pytest.fixture
def mri_manifest(mri_tree, tmp_path):
    path = tmp_path / "mri_splits.csv"
    prepare_mri(mri_tree, path)
    return mri_tree, path


@pytest.fixture
def pubmed_tree(tmp_path):
    root = tmp_path / "pubmed_fixture"
    root.mkdir()
    for split, count in [("train", 8), ("dev", 4), ("test", 4)]:
        records = []
        for index in range(count):
            records.append(f"###{split}_{index}")
            for label in NLP_CLASSES:
                records.append(f"{label}\tThe {label.lower()} sentence in abstract {index}.")
            records.append("")
        (root / f"{split}.txt").write_text("\n".join(records), encoding="utf-8")
    return root


@pytest.fixture
def pubmed_manifest(pubmed_tree, tmp_path):
    path = tmp_path / "pubmed_splits.csv"
    prepare_pubmed(pubmed_tree, path)
    return path


@pytest.fixture(scope="module")
def trained_mri(tmp_path_factory):
    """An actual one-epoch training on artificial noise. Never a clinical-quality fixture."""
    from medical_ai.workflows import train_mri

    root = tmp_path_factory.mktemp("mri_integration")
    data = root / "data"
    rng = np.random.default_rng(456)
    for source, count in [("Training", 8), ("Testing", 2)]:
        for label in MRI_CLASSES:
            folder = data / source / label
            folder.mkdir(parents=True)
            for index in range(count):
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(
                    folder / f"{index}.png"
                )
    manifest = root / "splits.csv"
    prepare_mri(data, manifest)
    run = root / "run"
    train_mri(
        data,
        manifest,
        run,
        model_name="resnet18",
        pretrained=False,
        epochs=1,
        batch_size=8,
        image_size=64,
        dropout=0.0,
        device="cpu",
    )
    return data, run
