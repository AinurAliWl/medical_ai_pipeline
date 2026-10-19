import shutil

import pandas as pd
import pytest
from PIL import Image

from medical_ai.data import (
    MRI_CLASSES,
    assert_disjoint,
    load_mri_manifest,
    load_pubmed_manifest,
    prepare_mri,
    prepare_pubmed,
    read_pubmed,
    stratified_subset,
)


def test_holdout_duplicate_is_removed_from_training(mri_tree, tmp_path):
    shutil.copyfile(mri_tree / "Training/glioma/0.png", mri_tree / "Testing/glioma/copied.png")
    path = tmp_path / "splits.csv"
    report = prepare_mri(mri_tree, path)
    frame = load_mri_manifest(mri_tree, path)
    assert "Training/glioma/0.png" not in set(frame.relative_path)
    assert "Testing/glioma/copied.png" in set(frame.relative_path)
    assert report["removed_duplicates_or_holdout_patient_overlaps"] == 1
    assert_disjoint(frame, "pixel_sha256")
    assert not report["patient_independence_verified"]


def test_conflicting_labels_stop_preparation(mri_tree, tmp_path):
    shutil.copyfile(mri_tree / "Training/glioma/0.png", mri_tree / "Testing/meningioma/conflict.png")
    with pytest.raises(ValueError, match="conflicting labels"):
        prepare_mri(mri_tree, tmp_path / "splits.csv")


def test_patient_groups_do_not_cross_splits(mri_tree, tmp_path):
    rows = []
    for path in sorted(mri_tree.rglob("*.png")):
        relative = path.relative_to(mri_tree)
        source, label, filename = relative.parts
        rows.append(
            {
                "relative_path": relative.as_posix(),
                "patient_id": f"{source}_{label}_{int(filename.split('.')[0]) // 2}",
            }
        )
    patients = tmp_path / "patients.csv"
    pd.DataFrame(rows).to_csv(patients, index=False)
    manifest = tmp_path / "group_splits.csv"
    report = prepare_mri(mri_tree, manifest, patients_csv=patients)
    frame = load_mri_manifest(mri_tree, manifest)
    assert_disjoint(frame, "patient_id")
    assert report["patient_independence_verified"]


def test_data_changes_invalidate_a_manifest(mri_manifest):
    root, manifest = mri_manifest
    Image.new("RGB", (32, 32), "red").save(root / "Training/glioma/0.png")
    with pytest.raises(ValueError, match="changed since"):
        load_mri_manifest(root, manifest)


def test_class_ordered_prefix_is_not_used_for_gan_subset():
    frame = pd.DataFrame(
        {
            "label": [label for label in MRI_CLASSES for _ in range(100)],
            "relative_path": [str(i) for i in range(400)],
        }
    )
    subset = stratified_subset(frame, 12, 42)
    assert len(subset) == 12
    assert set(subset.label) == set(MRI_CLASSES)
    assert subset.label.value_counts().tolist() == [3, 3, 3, 3]


def test_pubmed_limits_keep_whole_abstracts(pubmed_tree, tmp_path):
    manifest = tmp_path / "nlp.csv"
    prepare_pubmed(pubmed_tree, manifest, max_train_abstracts=3, max_val_abstracts=2)
    frame = load_pubmed_manifest(manifest)
    train = frame[frame.split == "train"]
    assert train.abstract_id.nunique() == 3
    assert train.groupby("abstract_id").size().eq(5).all()
    assert_disjoint(frame, "abstract_id")


def test_abstract_leakage_is_rejected(pubmed_tree, tmp_path):
    shutil.copyfile(pubmed_tree / "train.txt", pubmed_tree / "test.txt")
    with pytest.raises(ValueError, match="Data leakage"):
        prepare_pubmed(pubmed_tree, tmp_path / "invalid.csv")


def test_empty_csv_text_is_rejected_before_string_conversion(tmp_path):
    source = tmp_path / "train.csv"
    source.write_text("abstract_id,abstract_text,target\n1,,METHODS\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty texts"):
        read_pubmed(source)
