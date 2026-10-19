"""Explicit dataset loading, persisted splits and leakage checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .common import safe_relative_path, sha256_file, write_json

MRI_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NLP_CLASSES = ["BACKGROUND", "CONCLUSIONS", "METHODS", "OBJECTIVE", "RESULTS"]
SPLITS = {"train", "val", "test"}


def assert_disjoint(frame: pd.DataFrame, key: str) -> None:
    if frame[key].isna().any():
        raise ValueError(f"Missing values in split key {key}.")
    overlap = frame.groupby(key)["split"].nunique()
    if (overlap > 1).any():
        raise ValueError(f"Data leakage: {int((overlap > 1).sum())} {key} values cross splits.")


def validate_splits(frame: pd.DataFrame, classes: list[str], group_key: str) -> None:
    if set(frame["split"].unique()) != SPLITS:
        raise ValueError("A manifest must contain nonempty train, val and test splits.")
    if set(frame["label"].unique()) != set(classes):
        raise ValueError("Unexpected or missing class labels.")
    for split, part in frame.groupby("split"):
        if set(part["label"]) != set(classes):
            raise ValueError(f"Split {split} does not contain every class.")
    assert_disjoint(frame, group_key)


def stratified_subset(frame: pd.DataFrame, maximum: int | None, seed: int) -> pd.DataFrame:
    """Bound data size without selecting class-ordered prefixes or dropping rare classes."""
    if maximum is None or maximum >= len(frame):
        return frame.copy().reset_index(drop=True)
    counts = frame["label"].value_counts().sort_index()
    if maximum < len(counts):
        raise ValueError("The subset size must be at least the number of classes.")
    quotas = np.maximum(1, np.floor(counts.to_numpy() / len(frame) * maximum).astype(int))
    while quotas.sum() > maximum:
        candidates = np.where(quotas > 1)[0]
        quotas[candidates[np.argmax(quotas[candidates])]] -= 1
    while quotas.sum() < maximum:
        remaining = counts.to_numpy() - quotas
        quotas[np.argmax(remaining)] += 1
    parts = [
        frame[frame["label"] == label].sample(int(n), random_state=seed)
        for label, n in zip(counts.index, quotas)
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare_mri(
    data_dir: str | Path,
    output: str | Path,
    seed: int = 42,
    val_fraction: float = 0.2,
    patients_csv: str | Path | None = None,
) -> dict:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must lie between 0 and 1.")
    data_dir, output = Path(data_dir).resolve(), Path(output)
    if output.exists():
        raise ValueError(f"Manifest already exists: {output}; choose a new output path.")
    rows = []
    for source in ["Training", "Testing"]:
        for label in MRI_CLASSES:
            folder = data_dir / source / label
            if not folder.is_dir():
                raise ValueError(f"Missing dataset directory: {folder}")
            paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if not paths:
                raise ValueError(f"No images in {folder}")
            for path in paths:
                with Image.open(path) as source_image:
                    image = ImageOps.exif_transpose(source_image).convert("RGB")
                    pixels = f"{image.width}x{image.height}:RGB:".encode() + image.tobytes()
                rows.append(
                    {
                        "relative_path": path.relative_to(data_dir).as_posix(),
                        "label": label,
                        "source": source,
                        "sha256": sha256_file(path),
                        "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                    }
                )
    frame = pd.DataFrame(rows)
    conflicts = frame.groupby("pixel_sha256")["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Identical decoded images have conflicting labels; review the dataset first.")
    if patients_csv:
        patients = pd.read_csv(patients_csv, dtype=str).fillna("")
        if not {"relative_path", "patient_id"}.issubset(patients.columns):
            raise ValueError("Patient CSV requires relative_path,patient_id columns.")
        if patients["relative_path"].duplicated().any():
            raise ValueError("Patient CSV has duplicate image paths.")
        frame = frame.merge(
            patients[["relative_path", "patient_id"]], on="relative_path", how="left", validate="one_to_one"
        )
        if frame["patient_id"].isna().any() or (frame["patient_id"] == "").any():
            raise ValueError("Patient metadata must cover every image with a nonempty patient ID.")
        # Identical scans cannot belong to different patient groups.
        if (frame.groupby("pixel_sha256")["patient_id"].nunique() > 1).any():
            raise ValueError("Identical images map to different patients; review the patient CSV.")
        frame["group"] = frame["patient_id"]
    else:
        frame["group"] = frame["pixel_sha256"]
    original_count = len(frame)
    # Keep the official holdout in priority. Remove its exact duplicates (and known patients) from training.
    test = frame[frame["source"] == "Testing"].drop_duplicates("pixel_sha256").copy()
    train_pool = frame[frame["source"] == "Training"].copy()
    train_pool = train_pool[~train_pool["pixel_sha256"].isin(test["pixel_sha256"])]
    train_pool = train_pool[~train_pool["group"].isin(test["group"])].drop_duplicates("pixel_sha256")
    if patients_csv:
        candidates = GroupShuffleSplit(n_splits=64, test_size=val_fraction, random_state=seed)
        best = None
        for train_idx, val_idx in candidates.split(train_pool, groups=train_pool["group"]):
            train, val = train_pool.iloc[train_idx], train_pool.iloc[val_idx]
            if set(train["label"]) == set(MRI_CLASSES) and set(val["label"]) == set(MRI_CLASSES):
                score = abs(len(val) / len(train_pool) - val_fraction)
                score += (
                    (
                        val["label"].value_counts(normalize=True).reindex(MRI_CLASSES, fill_value=0)
                        - train_pool["label"].value_counts(normalize=True).reindex(MRI_CLASSES, fill_value=0)
                    )
                    .abs()
                    .sum()
                )
                if best is None or score < best[0]:
                    best = (score, train.copy(), val.copy())
        if best is None:
            raise ValueError("Cannot form patient-disjoint train/val splits containing every class.")
        _, train, val = best
    else:
        train, val = train_test_split(
            train_pool, test_size=val_fraction, stratify=train_pool["label"], random_state=seed
        )
    final = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    final = final.sort_values(["split", "relative_path"]).reset_index(drop=True)
    validate_splits(final, MRI_CLASSES, "group")
    assert_disjoint(final, "pixel_sha256")
    output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output, index=False)
    report = {
        "seed": seed,
        "manifest_sha256": sha256_file(output),
        "original_images": original_count,
        "retained_images": len(final),
        "removed_duplicates_or_holdout_patient_overlaps": original_count - len(final),
        "split_unit": "patient" if patients_csv else "image_after_exact_pixel_deduplication",
        "patient_independence_verified": bool(patients_csv),
        "near_duplicates_checked": False,
        "counts": final.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }
    write_json(output.with_suffix(".json"), report)
    return report


def load_mri_manifest(data_dir: str | Path, manifest: str | Path, verify_files: bool = True) -> pd.DataFrame:
    frame = pd.read_csv(manifest, dtype=str).fillna("")
    needed = {"relative_path", "label", "split", "group", "sha256", "pixel_sha256"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"MRI manifest is missing columns: {needed - set(frame.columns)}")
    validate_splits(frame, MRI_CLASSES, "group")
    assert_disjoint(frame, "pixel_sha256")
    if frame["relative_path"].duplicated().any() or frame["pixel_sha256"].duplicated().any():
        raise ValueError("MRI manifest contains duplicate paths or exact duplicate decoded images.")
    for row in frame.itertuples():
        path = safe_relative_path(Path(data_dir), row.relative_path)
        if not path.is_file():
            raise ValueError(f"Missing image: {path}")
        if verify_files and sha256_file(path) != row.sha256:
            raise ValueError(f"Image changed since split creation: {row.relative_path}")
    return frame


def read_pubmed(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype=str).fillna("")
        frame = frame.rename(columns={"abstract_text": "text", "target": "label"})
        if not {"abstract_id", "text", "label"}.issubset(frame.columns):
            raise ValueError("PubMed CSV requires abstract_id and text/abstract_text, label/target columns.")
        frame = frame[["abstract_id", "text", "label"]].copy()
        frame["line_number"] = frame.groupby("abstract_id").cumcount()
    else:
        rows, abstract_id, line_number = [], None, 0
        for raw in path.read_text(encoding="utf-8").splitlines():
            if raw.startswith("###"):
                abstract_id, line_number = raw[3:].strip(), 0
            elif raw.strip():
                if abstract_id is None or "\t" not in raw:
                    raise ValueError(f"Invalid PubMed RCT record in {path.name}.")
                label, text = raw.split("\t", 1)
                rows.append(
                    {
                        "abstract_id": abstract_id,
                        "line_number": line_number,
                        "text": text.strip(),
                        "label": label.strip(),
                    }
                )
                line_number += 1
        frame = pd.DataFrame(rows, columns=["abstract_id", "line_number", "text", "label"])
    if (
        frame.empty
        or (frame["text"].str.strip() == "").any()
        or (frame["abstract_id"].str.strip() == "").any()
    ):
        raise ValueError("PubMed contains empty texts or abstract IDs.")
    if not set(frame["label"]).issubset(NLP_CLASSES):
        raise ValueError("PubMed contains empty or unknown labels.")
    frame["sample_id"] = frame["abstract_id"].astype(str) + ":" + frame["line_number"].astype(str)
    return frame


def prepare_pubmed(
    data_dir: str | Path,
    output: str | Path,
    seed: int = 42,
    max_train_abstracts: int | None = None,
    max_val_abstracts: int | None = None,
) -> dict:
    data_dir, output = Path(data_dir), Path(output)
    if output.exists():
        raise ValueError(f"Manifest already exists: {output}; choose a new output path.")
    parts, sources = [], {}
    for split, filename, maximum in [
        ("train", "train", max_train_abstracts),
        ("val", "dev", max_val_abstracts),
        ("test", "test", None),
    ]:
        options = [p for p in [data_dir / f"{filename}.txt", data_dir / f"{filename}.csv"] if p.is_file()]
        if len(options) != 1:
            raise ValueError(f"Provide exactly one {filename}.txt or {filename}.csv in {data_dir}.")
        path = options[0]
        frame = read_pubmed(path)
        sources[split] = {"file": path.name, "sha256": sha256_file(path)}
        if maximum is not None:
            if maximum < 1:
                raise ValueError("Abstract limits must be positive.")
            ids = pd.Series(sorted(frame["abstract_id"].unique()))
            chosen = ids.sample(min(maximum, len(ids)), random_state=seed)
            frame = frame[frame["abstract_id"].isin(chosen)]
        parts.append(frame.assign(split=split))
    final = pd.concat(parts).reset_index(drop=True)
    validate_splits(final, NLP_CLASSES, "abstract_id")
    if final["sample_id"].duplicated().any():
        raise ValueError("Duplicate PubMed sentence identifiers.")
    output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output, index=False)
    report = {
        "seed": seed,
        "dataset_directory": data_dir.name,
        "sources": sources,
        "manifest_sha256": sha256_file(output),
        "split_unit": "abstract",
        "counts": final.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }
    write_json(output.with_suffix(".json"), report)
    return report


def load_pubmed_manifest(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str).fillna("")
    needed = {"text", "label", "abstract_id", "sample_id", "split"}
    if not needed.issubset(frame.columns):
        raise ValueError("Invalid PubMed manifest.")
    validate_splits(frame, NLP_CLASSES, "abstract_id")
    if frame["sample_id"].duplicated().any() or (frame["text"].str.strip() == "").any():
        raise ValueError("Empty text or duplicate sentence IDs in PubMed manifest.")
    return frame
