"""Shared I/O, metric and split helpers; no plotting side effects."""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .mil_data import PatientRecord


def resolve_device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else ("cpu" if value == "auto" else value))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def label_sources(label_csv: Path, source_column: int) -> Dict[str, str]:
    table = pd.read_csv(label_csv, header=None, dtype=str)
    if source_column >= table.shape[1]:
        raise ValueError(f"source column {source_column} is out of range")
    return {
        str(row.iloc[0]).strip(): str(row.iloc[source_column]).strip()
        for _, row in table.iterrows()
        if str(row.iloc[0]).strip() and str(row.iloc[0]).strip().lower() not in {"patient_id", "patient", "sample_id", "id"}
    }


def count_by_label(records: Sequence[PatientRecord], classes: Sequence[str]) -> Dict[str, int]:
    counts = Counter(record.label for record in records)
    return {name: int(counts.get(name, 0)) for name in classes}


def split_train_val(records: Sequence[PatientRecord], val_size: float, seed: int) -> tuple[list[PatientRecord], list[PatientRecord]]:
    records = list(records)
    if val_size <= 0 or len(records) < 10:
        return records, []
    labels = [record.label_id for record in records]
    stratify = labels if min(Counter(labels).values()) >= 2 else None
    try:
        train, val = train_test_split(records, test_size=val_size, random_state=seed, stratify=stratify)
    except ValueError:
        train, val = train_test_split(records, test_size=val_size, random_state=seed)
    return list(train), list(val)


def make_internal_folds(records: Sequence[PatientRecord], n_splits: int, val_size: float, seed: int) -> list[tuple[list[PatientRecord], list[PatientRecord], list[PatientRecord]]]:
    labels = [record.label_id for record in records]
    if n_splits > min(Counter(labels).values()):
        raise ValueError(f"Cannot create {n_splits} stratified folds; smallest class has {min(Counter(labels).values())} patients.")
    result = []
    items = list(records)
    for fold, (train_val_idx, test_idx) in enumerate(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(items)), labels), 1):
        train_val = [items[int(i)] for i in train_val_idx]
        train, val = split_train_val(train_val, val_size, seed + fold)
        result.append((train, val, [items[int(i)] for i in test_idx]))
    return result


def metrics_from_predictions(y_true: Sequence[int], y_pred: Sequence[int], y_prob: np.ndarray, classes: Sequence[str]) -> Dict[str, object]:
    y_true_array = np.asarray(y_true)
    per_class_auc: Dict[str, float | None] = {}
    auc_values: list[float] = []
    for idx, name in enumerate(classes):
        binary = (y_true_array == idx).astype(int)
        if binary.min() == binary.max():
            per_class_auc[name] = None
        else:
            value = float(roc_auc_score(binary, y_prob[:, idx]))
            per_class_auc[name] = value
            auc_values.append(value)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_auc": float(np.mean(auc_values)) if auc_values else float("nan"),
        "per_class_auc": per_class_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
    }


def summary_table(rows: Sequence[Dict[str, object]]) -> pd.DataFrame:
    raw = pd.DataFrame(rows)
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc"]
    return raw.groupby("model", as_index=False).agg(**{f"{metric}_mean": (metric, "mean") for metric in metrics}, **{f"{metric}_std": (metric, "std") for metric in metrics})


def write_fold_assignments(path: Path, folds: Sequence[tuple[list[PatientRecord], list[PatientRecord], list[PatientRecord]]], source_lookup: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "split", "patient_id", "label", "label_id", "source", "num_patches"])
        for fold_id, (train, val, test) in enumerate(folds, 1):
            for split, records in (("train", train), ("val", val), ("test", test)):
                for record in records:
                    writer.writerow([fold_id, split, record.patient_id, record.label, record.label_id, source_lookup.get(record.patient_id, ""), len(record.patch_paths)])
