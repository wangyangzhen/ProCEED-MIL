from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split


DEFAULT_CLASS_ORDER_5 = ["AML", "APL", "ALL", "CLL", "CML"]
IMAGE_EXTENSIONS = (".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp")
_PATIENT_RECORD_CACHE: Dict[Tuple[object, ...], Tuple[List["PatientRecord"], List[str], str]] = {}


@dataclass(frozen=True)
class PatientRecord:
    patient_id: str
    label: str
    label_id: int
    patch_paths: Tuple[Path, ...]


def read_label_rows(label_path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    with label_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for row in reader:
            row = [cell.strip() for cell in row]
            if row and row[0]:
                if not rows and row[0].strip().lower() in {"patient_id", "patient", "sample_id", "id"}:
                    continue
                rows.append(row)
    return rows


def subtype_to_original_five_class(row: Sequence[str], label_column: int, subtype_column: int) -> str:
    broad = row[label_column].strip().upper() if len(row) > label_column else ""
    subtype = row[subtype_column].strip().upper() if len(row) > subtype_column else broad

    if subtype in {"M3", "APL"}:
        return "APL"
    if broad in {"ALL", "CLL", "CML"}:
        return broad
    if subtype in {"ALL", "CLL", "CML"}:
        return subtype
    return "AML"


def infer_label_mode(
    rows: Sequence[Sequence[str]],
    mode: str,
    label_column: int,
    subtype_column: int,
) -> Tuple[str, List[str]]:
    if mode not in {"auto5", "column", "subtype5"}:
        raise ValueError(f"Unknown label mode: {mode}")

    labels_from_column = [row[label_column].strip().upper() for row in rows if len(row) > label_column]
    unique_column_labels = sorted(set(labels_from_column))
    if set(unique_column_labels) == set(DEFAULT_CLASS_ORDER_5):
        unique_column_labels = list(DEFAULT_CLASS_ORDER_5)

    if mode == "column":
        return "column", unique_column_labels
    if mode == "subtype5":
        return "subtype5", DEFAULT_CLASS_ORDER_5

    if len(unique_column_labels) >= 5:
        return "column", unique_column_labels
    if any(len(row) > subtype_column for row in rows):
        return "subtype5", DEFAULT_CLASS_ORDER_5
    return "column", unique_column_labels


def build_patient_records(
    patch_root: Path,
    label_path: Path,
    label_mode: str = "auto5",
    label_column: int = 1,
    subtype_column: int = 2,
    class_order: Sequence[str] | None = None,
    extensions: Sequence[str] = IMAGE_EXTENSIONS,
) -> Tuple[List[PatientRecord], List[str], str]:
    cache_key = (
        str(Path(patch_root).absolute()),
        str(Path(label_path).absolute()),
        label_mode,
        label_column,
        subtype_column,
        tuple(class_order) if class_order else None,
        tuple(extensions),
    )
    cached = _PATIENT_RECORD_CACHE.get(cache_key)
    if cached is not None:
        records, classes, resolved_mode = cached
        return records, classes, resolved_mode
    rows = read_label_rows(label_path)
    resolved_mode, inferred_classes = infer_label_mode(rows, label_mode, label_column, subtype_column)
    classes = [item.strip().upper() for item in class_order] if class_order else inferred_classes
    label_to_id = {label: idx for idx, label in enumerate(classes)}

    records: List[PatientRecord] = []
    missing_folders: List[str] = []
    missing_labels: List[str] = []
    normalized_exts = tuple(ext.lower() for ext in extensions)

    for row in rows:
        patient_id = row[0].strip()
        if resolved_mode == "subtype5":
            label = subtype_to_original_five_class(row, label_column, subtype_column)
        else:
            label = row[label_column].strip().upper()

        patient_dir = patch_root / patient_id
        if not patient_dir.is_dir():
            missing_folders.append(patient_id)
            continue
        with os.scandir(patient_dir) as entries:
            patch_paths = tuple(
                sorted(
                    (Path(entry.path) for entry in entries if entry.is_file() and Path(entry.name).suffix.lower() in normalized_exts),
                    key=lambda path: path.name,
                )
            )
        if not patch_paths:
            continue
        if label not in label_to_id:
            missing_labels.append(label)
            continue
        records.append(PatientRecord(patient_id, label, label_to_id[label], patch_paths))

    if missing_folders:
        preview = ", ".join(missing_folders[:5])
        raise FileNotFoundError(f"{len(missing_folders)} label rows have no patch folder, e.g. {preview}")
    if missing_labels:
        preview = ", ".join(sorted(set(missing_labels))[:5])
        raise ValueError(f"Labels not present in class order: {preview}")
    if not records:
        raise RuntimeError("No patient records with patch images were found.")

    result = (records, classes, resolved_mode)
    _PATIENT_RECORD_CACHE[cache_key] = result
    return result


def build_patient_records_from_feature_cache(
    cache: Dict[str, object],
    class_order: Sequence[str] | None = None,
) -> Tuple[List[PatientRecord], List[str], str]:
    """Build MIL records from an existing frozen-feature cache without scanning images."""
    metadata = cache.get("metadata", {})
    # Cache metadata ``classes`` refers to the upstream CellClass encoder
    # (cytology classes), whereas MIL labels are the five diagnoses held
    # in each patient entry.  Validate against patient labels instead.
    requested = [str(value).upper() for value in class_order] if class_order else []
    patients = cache.get("patients", {})
    if not patients:
        raise ValueError("Feature cache contains no patients")
    records: List[PatientRecord] = []
    for patient_id, entry in patients.items():
        label = str(entry["label"]).upper()
        label_id = int(entry["label_id"])
        if requested and label not in requested:
            raise ValueError(f"Cached patient {patient_id!r} has diagnosis {label!r} outside requested classes {requested}")
        if requested and label_id != requested.index(label):
            raise ValueError(f"Cached patient {patient_id!r} has inconsistent label index for {label!r}")
        placeholder_paths = tuple(Path(str(name)) for name in entry.get("patch_names", []))
        if not placeholder_paths:
            raise ValueError(f"Cached patient {patient_id!r} has no features")
        records.append(PatientRecord(str(patient_id), label, label_id, placeholder_paths))
    records.sort(key=lambda record: record.patient_id)
    if not requested:
        requested = sorted({record.label for record in records})
    return records, requested, "feature_cache"


def split_records(
    records: Sequence[PatientRecord],
    test_size: float,
    val_size: float,
    seed: int,
) -> Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]:
    labels = [record.label_id for record in records]
    train_records, test_records = train_test_split(
        list(records),
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    val_records: List[PatientRecord] = []
    if val_size > 0:
        train_labels = [record.label_id for record in train_records]
        relative_val_size = val_size / (1.0 - test_size)
        train_records, val_records = train_test_split(
            train_records,
            test_size=relative_val_size,
            random_state=seed,
            stratify=train_labels,
        )

    return list(train_records), list(val_records), list(test_records)


def save_split_csv(
    split_path: Path,
    train_records: Sequence[PatientRecord],
    val_records: Sequence[PatientRecord],
    test_records: Sequence[PatientRecord],
) -> None:
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "patient_id", "label", "label_id", "num_patches"])
        for split_name, records in (("train", train_records), ("val", val_records), ("test", test_records)):
            for record in records:
                writer.writerow([split_name, record.patient_id, record.label, record.label_id, len(record.patch_paths)])


def load_fold_split_csv(
    split_path: Path,
    records: Sequence[PatientRecord],
) -> Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]:
    lookup = {record.patient_id: record for record in records}
    splits: Dict[str, List[PatientRecord]] = {"train": [], "val": [], "test": []}
    seen: set[Tuple[str, str]] = set()
    seen_patient_split: Dict[str, str] = {}
    with split_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Fold split CSV has no header: {split_path}")
        required = {"split", "patient_id"}
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Fold split CSV is missing columns {sorted(missing)}: {split_path}")
        for row in reader:
            split_name = str(row.get("split", "")).strip().lower()
            patient_id = str(row.get("patient_id", "")).strip()
            if not patient_id:
                continue
            if split_name not in splits:
                raise ValueError(f"Unknown split {split_name!r} in {split_path}")
            if patient_id not in lookup:
                raise KeyError(f"Patient {patient_id!r} from {split_path} is not present in the image dataset")
            record = lookup[patient_id]
            label = str(row.get("label", "")).strip().upper()
            if label and label != record.label:
                raise ValueError(
                    f"Label mismatch for {patient_id!r} in {split_path}: split has {label}, dataset has {record.label}"
                )
            key = (split_name, patient_id)
            if key in seen:
                raise ValueError(f"Duplicate patient {patient_id!r} in split {split_name!r}: {split_path}")
            if patient_id in seen_patient_split:
                raise ValueError(
                    f"Patient {patient_id!r} appears in both {seen_patient_split[patient_id]!r} and {split_name!r}: {split_path}"
                )
            seen.add(key)
            seen_patient_split[patient_id] = split_name
            splits[split_name].append(record)
    if not splits["train"] or not splits["test"]:
        raise ValueError(f"Fold split must contain at least train and test rows: {split_path}")
    return splits["train"], splits["val"], splits["test"]


def load_precomputed_folds(
    fold_root: Path,
    records: Sequence[PatientRecord],
    expected_folds: int | None = None,
) -> Tuple[List[int], List[Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]]]:
    fold_root = Path(fold_root)
    candidates: List[Tuple[int, Path]] = []
    for path in fold_root.glob("fold_*"):
        if not path.is_dir():
            continue
        split_path = path / "split.csv"
        if not split_path.is_file():
            continue
        suffix = path.name.split("fold_", 1)[-1]
        try:
            fold_id = int(suffix)
        except ValueError:
            continue
        candidates.append((fold_id, split_path))
    candidates.sort(key=lambda item: item[0])
    if expected_folds and expected_folds > 0:
        required = set(range(1, expected_folds + 1))
        available = {fold_id for fold_id, _path in candidates}
        missing = sorted(required.difference(available))
        if missing:
            raise FileNotFoundError(f"Missing precomputed fold split(s) under {fold_root}: {missing}")
        candidates = [item for item in candidates if item[0] in required]
    if not candidates:
        raise FileNotFoundError(f"No fold_*/split.csv files found under {fold_root}")
    fold_ids: List[int] = []
    folds: List[Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]] = []
    for fold_id, split_path in candidates:
        fold_ids.append(fold_id)
        folds.append(load_fold_split_csv(split_path, records))
    return fold_ids, folds


def load_precomputed_folds_csv(
    split_csv: Path,
    records: Sequence[PatientRecord],
    expected_folds: int | None = None,
) -> Tuple[List[int], List[Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]]]:
    lookup = {record.patient_id: record for record in records}
    split_csv = Path(split_csv)
    if not split_csv.is_file():
        raise FileNotFoundError(f"Precomputed fold CSV not found: {split_csv}")
    with split_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        if reader.fieldnames is None:
            raise ValueError(f"Fold CSV has no header: {split_csv}")
        required = {"fold", "split", "patient_id"}
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Fold CSV is missing columns {sorted(missing)}: {split_csv}")
        grouped: Dict[int, Dict[str, List[PatientRecord]]] = {}
        seen: Dict[int, Dict[str, str]] = {}
        for row in reader:
            raw_fold = str(row.get("fold", "")).strip()
            if not raw_fold:
                continue
            try:
                fold_id = int(raw_fold)
            except ValueError as exc:
                raise ValueError(f"Invalid fold id {raw_fold!r} in {split_csv}") from exc
            split_name = str(row.get("split", "")).strip().lower()
            patient_id = str(row.get("patient_id", "")).strip()
            if not patient_id:
                continue
            if split_name not in {"train", "val", "test"}:
                raise ValueError(f"Unknown split {split_name!r} in {split_csv}")
            if patient_id not in lookup:
                raise KeyError(f"Patient {patient_id!r} from {split_csv} is not present in the image dataset")
            record = lookup[patient_id]
            label = str(row.get("label", "")).strip().upper()
            if label and label != record.label:
                raise ValueError(
                    f"Label mismatch for {patient_id!r} in {split_csv}: split has {label}, dataset has {record.label}"
                )
            fold_splits = grouped.setdefault(fold_id, {"train": [], "val": [], "test": []})
            fold_seen = seen.setdefault(fold_id, {})
            if patient_id in fold_seen:
                raise ValueError(
                    f"Patient {patient_id!r} appears in both {fold_seen[patient_id]!r} and {split_name!r} "
                    f"for fold {fold_id} in {split_csv}"
                )
            fold_seen[patient_id] = split_name
            fold_splits[split_name].append(record)
    if expected_folds and expected_folds > 0:
        required_fold_ids = set(range(1, expected_folds + 1))
        missing_folds = sorted(required_fold_ids.difference(grouped))
        if missing_folds:
            raise ValueError(f"Fold CSV is missing fold(s) {missing_folds}: {split_csv}")
        fold_ids = sorted(required_fold_ids)
    else:
        fold_ids = sorted(grouped)
    if not fold_ids:
        raise ValueError(f"Fold CSV contains no fold rows: {split_csv}")
    folds: List[Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]] = []
    for fold_id in fold_ids:
        splits = grouped[fold_id]
        if not splits["train"] or not splits["test"]:
            raise ValueError(f"Fold {fold_id} must contain at least train and test rows: {split_csv}")
        folds.append((splits["train"], splits["val"], splits["test"]))
    return fold_ids, folds


def group_by_label(records: Iterable[PatientRecord]) -> Dict[int, List[PatientRecord]]:
    grouped: Dict[int, List[PatientRecord]] = {}
    for record in records:
        grouped.setdefault(record.label_id, []).append(record)
    return grouped


def sample_patient(
    records: Sequence[PatientRecord],
    grouped_records: Dict[int, List[PatientRecord]],
    rng: random.Random,
    balanced: bool = True,
) -> PatientRecord:
    if balanced:
        label_id = rng.choice(list(grouped_records.keys()))
        return rng.choice(grouped_records[label_id])
    return rng.choice(list(records))


def sample_patch_paths(record: PatientRecord, bag_size: int, rng: random.Random) -> List[Path]:
    paths = list(record.patch_paths)
    if len(paths) >= bag_size:
        return rng.sample(paths, bag_size)
    return [rng.choice(paths) for _ in range(bag_size)]


def augment_pil_image(image: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    angle = rng.uniform(-15.0, 15.0)
    image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.8, 1.2))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.8, 1.2))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.8, 1.2))
    return image


def load_bag_tensor(
    patch_paths: Sequence[Path],
    image_size: int,
    normalize: str,
    device: torch.device,
    train: bool,
    rng: random.Random,
) -> torch.Tensor:
    tensors: List[torch.Tensor] = []
    for path in patch_paths:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            if train:
                image = augment_pil_image(image, rng)
            array = np.asarray(image, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(array).permute(2, 0, 1)
        if normalize == "imagenet":
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
            tensor = (tensor - mean) / std
        elif normalize == "original-test":
            mean = torch.tensor([0.15, 0.35, 0.35], dtype=tensor.dtype).view(3, 1, 1)
            std = torch.tensor([0.25, 0.26, 0.28], dtype=tensor.dtype).view(3, 1, 1)
            tensor = (tensor - mean) / std
        elif normalize != "none":
            raise ValueError(f"Unknown normalization mode: {normalize}")
        tensors.append(tensor)

    return torch.stack(tensors, dim=0).to(device, non_blocking=True)
