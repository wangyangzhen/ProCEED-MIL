"""Batched training and evaluation loops."""
from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path
from typing import Dict, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .mil_data import PatientRecord, group_by_label
from .models import (
    CachedFeatureMIL,
    PrototypeAbundanceMIL,
    PrototypeBase,
    PrototypeLinearContributionMIL,
    initialize_prototypes,
    sample_feature_bag,
)
from .utils import metrics_from_predictions, write_json


def _prediction_frame(
    records: Sequence[PatientRecord],
    probabilities: Sequence[np.ndarray],
    classes: Sequence[str],
    source_lookup: Dict[str, str],
    cache: Dict[str, object],
    split: str,
    abundances: Sequence[np.ndarray] | None = None,
    diagnostics: Sequence[Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    rows = []
    for index, (record, probs) in enumerate(zip(records, probabilities)):
        pred = int(np.argmax(probs))
        row = {
            "patient_id": record.patient_id,
            "source": source_lookup.get(record.patient_id, ""),
            "split": split,
            "true_label": record.label,
            "pred_label": classes[pred],
            "correct": int(pred == record.label_id),
            "num_cached_patches": int(cache["patients"][record.patient_id]["features"].shape[0]),
        }
        row.update({f"prob_{name}": float(value) for name, value in zip(classes, probs)})
        if abundances is not None:
            row.update({f"proto_{proto}": float(value) for proto, value in enumerate(abundances[index])})
        if diagnostics is not None:
            row.update({key: float(value) for key, value in diagnostics[index].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _record_batches(records: Sequence[PatientRecord], batch_size: int) -> Iterator[list[PatientRecord]]:
    if batch_size < 1:
        raise ValueError("patient batch size must be >= 1")
    for start in range(0, len(records), batch_size):
        yield list(records[start : start + batch_size])


def _balanced_epoch_batches(
    grouped: Mapping[int, Sequence[PatientRecord]],
    rng: random.Random,
    num_patient_bags: int,
    batch_size: int,
    bag_lengths: Mapping[str, int] | None = None,
) -> Iterator[list[PatientRecord]]:
    """Sample a class-balanced patient multiset, then batch it.

    For all-cell training, neighboring bag lengths are grouped before the list
    of batches is shuffled.  This changes neither patient exposures nor their
    class distribution, while avoiding needless padded-cell computation.
    """
    labels = list(grouped)
    sampled = [rng.choice(grouped[rng.choice(labels)]) for _ in range(num_patient_bags)]
    if bag_lengths is not None and batch_size > 1:
        sampled.sort(key=lambda record: bag_lengths[record.patient_id])
        batches = list(_record_batches(sampled, batch_size))
        rng.shuffle(batches)
        yield from batches
    else:
        yield from _record_batches(sampled, batch_size)


def _stage_features(
    cache: Dict[str, object],
    records: Sequence[PatientRecord],
    device: torch.device,
    normalize: bool,
) -> Dict[str, torch.Tensor]:
    staged: Dict[str, torch.Tensor] = {}
    for record in records:
        value = cache["patients"][record.patient_id]["features"].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )
        staged[record.patient_id] = F.normalize(value, dim=1) if normalize else value
    return staged


def _collate_feature_batch(
    feature_store: Mapping[str, torch.Tensor],
    records: Sequence[PatientRecord],
    bag_size: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    bags = [sample_feature_bag(feature_store[record.patient_id], bag_size, rng, device) for record in records]
    lengths = torch.as_tensor([int(bag.shape[0]) for bag in bags], dtype=torch.long, device=device)
    padded = pad_sequence(bags, batch_first=True)
    mask = torch.arange(padded.shape[1], device=device).unsqueeze(0) < lengths.unsqueeze(1)
    return padded, mask


def _cache_feature_store(cache: Dict[str, object]) -> Dict[str, torch.Tensor]:
    return {patient_id: entry["features"] for patient_id, entry in cache["patients"].items()}


def _make_adam(
    parameters: Iterator[torch.nn.Parameter],
    args: object,
    device: torch.device,
) -> tuple[torch.optim.Adam, bool]:
    parameters = list(parameters)
    kwargs = {"lr": args.lr, "weight_decay": args.weight_decay}
    requested = bool(getattr(args, "fused_adam", False)) and device.type == "cuda"
    if requested:
        try:
            return torch.optim.Adam(parameters, fused=True, **kwargs), True
        except (RuntimeError, TypeError):
            pass
    return torch.optim.Adam(parameters, **kwargs), False


def _prototype_geometry(model: PrototypeBase) -> Dict[str, float]:
    with torch.no_grad():
        similarity = F.normalize(model.prototypes, dim=1) @ F.normalize(model.prototypes, dim=1).t()
        off_diagonal = ~torch.eye(model.num_prototypes, dtype=torch.bool, device=similarity.device)
        off_values = similarity[off_diagonal]
        # The diversity penalty includes all K² entries in its denominator.
        penalty = similarity.masked_fill(~off_diagonal, 0.0).pow(2).mean()
        return {
            "prototype_diversity_penalty": float(penalty.cpu()),
            "prototype_mean_abs_cosine": float(off_values.abs().mean().cpu()),
            "prototype_mean_cosine": float(off_values.mean().cpu()),
            "prototype_max_abs_cosine": float(off_values.abs().max().cpu()),
        }


def _append_prototype_diagnostic_means(metrics: Dict[str, object], predictions: pd.DataFrame) -> None:
    output_names = {
        "assignment_entropy": "mean_assignment_entropy",
        "assignment_entropy_normalized": "mean_assignment_entropy_normalized",
        "mean_max_assignment": "mean_max_assignment",
        "hard_prototypes_used": "mean_hard_prototypes_used",
        "abundance_entropy_normalized": "mean_abundance_entropy_normalized",
        "effective_prototypes": "mean_effective_prototypes",
        "max_prototype_abundance": "mean_max_prototype_abundance",
    }
    for column, output_name in output_names.items():
        if column in predictions:
            metrics[output_name] = float(predictions[column].mean())


def evaluate_basic(
    model: CachedFeatureMIL,
    cache: Dict[str, object],
    records: Sequence[PatientRecord],
    classes: Sequence[str],
    args: object,
    device: torch.device,
    source_lookup: Dict[str, str],
    split: str,
    seed: int,
    feature_store: Mapping[str, torch.Tensor] | None = None,
) -> tuple[Dict[str, object], pd.DataFrame]:
    model.eval()
    rng = random.Random(seed)
    repeats = int(args.eval_repeats if split == "test" else args.val_eval_repeats)
    if repeats < 1:
        repeats = 1
    patient_batch_size = int(getattr(args, "eval_patient_batch_size", 0))
    if patient_batch_size <= 0:
        patient_batch_size = int(getattr(args, "patient_batch_size", 1))
    store = feature_store or _cache_feature_store(cache)
    probability_sums = np.zeros((len(records), len(classes)), dtype=np.float64)
    amp_enabled = bool(args.amp) and device.type == "cuda"
    with torch.inference_mode():
        for _ in range(repeats):
            offset = 0
            for batch_records in _record_batches(records, patient_batch_size):
                features, mask = _collate_feature_batch(store, batch_records, args.bag_size, rng, device)
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    probs = model(features, mask)["probs"]
                batch_length = len(batch_records)
                probability_sums[offset : offset + batch_length] += probs.float().cpu().numpy()
                offset += batch_length
    probabilities = probability_sums / repeats
    predictions = _prediction_frame(records, probabilities, classes, source_lookup, cache, split)
    metrics = metrics_from_predictions(
        [record.label_id for record in records],
        np.argmax(probabilities, axis=1),
        probabilities,
        classes,
    )
    metrics["num_patients"] = len(records)
    return metrics, predictions


def export_basic_cell_attention(
    model: CachedFeatureMIL,
    cache: Dict[str, object],
    records: Sequence[PatientRecord],
    classes: Sequence[str],
    args: object,
    device: torch.device,
    source_lookup: Dict[str, str],
    split: str,
    output_path: Path,
    feature_store: Mapping[str, torch.Tensor] | None = None,
) -> None:
    """Export deterministic all-cell class-specific attention for audit/figures.

    Attention is normalized within each patient and class.  Keeping every
    class-specific value (rather than only the predicted-class value) allows
    later comparison of ranking stability, top-cell overlap and attention mass
    by cell class without re-running the trained model.
    """
    if int(args.bag_size) > 0:
        raise ValueError("Cell-level attention export requires all-cell evaluation (--bag-size 0).")
    model.eval()
    patient_batch_size = int(getattr(args, "eval_patient_batch_size", 0))
    if patient_batch_size <= 0:
        patient_batch_size = int(getattr(args, "patient_batch_size", 1))
    store = feature_store or _cache_feature_store(cache)
    amp_enabled = bool(args.amp) and device.type == "cuda"
    rows: list[dict[str, object]] = []
    rng = random.Random(0)
    with torch.inference_mode():
        for batch_records in _record_batches(records, patient_batch_size):
            features, mask = _collate_feature_batch(store, batch_records, 0, rng, device)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(features, mask)
            attentions = outputs["attention"].float().cpu()
            predictions = outputs["pred"].cpu().tolist()
            for batch_index, record in enumerate(batch_records):
                num_cells = int(mask[batch_index].sum().item())
                values = attentions[batch_index, :, :num_cells].transpose(0, 1).numpy()
                names = list(cache["patients"][record.patient_id].get("patch_names", []))
                if len(names) != num_cells:
                    names = [f"cell_{index:06d}" for index in range(num_cells)]
                predicted_index = int(predictions[batch_index])
                for cell_index, (patch_name, attention_values) in enumerate(zip(names, values)):
                    row: dict[str, object] = {
                        "patient_id": record.patient_id,
                        "source": source_lookup.get(record.patient_id, ""),
                        "split": split,
                        "true_label": record.label,
                        "pred_label": classes[predicted_index],
                        "cell_index": cell_index,
                        "patch_name": str(patch_name),
                        "attention_true_class": float(attention_values[record.label_id]),
                        "attention_pred_class": float(attention_values[predicted_index]),
                    }
                    row.update(
                        {
                            f"attention_{class_name}": float(value)
                            for class_name, value in zip(classes, attention_values)
                        }
                    )
                    rows.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, compression="gzip")


def evaluate_prototype(
    model: PrototypeBase,
    cache: Dict[str, object],
    records: Sequence[PatientRecord],
    classes: Sequence[str],
    device: torch.device,
    source_lookup: Dict[str, str],
    split: str,
    patient_batch_size: int = 1,
    feature_store: Mapping[str, torch.Tensor] | None = None,
    features_normalized: bool = False,
) -> tuple[Dict[str, object], pd.DataFrame]:
    model.eval()
    store = feature_store or _cache_feature_store(cache)
    probabilities: list[np.ndarray] = []
    abundances: list[np.ndarray] = []
    diagnostics: list[Dict[str, float]] = []
    rng = random.Random(0)
    log_k = math.log(model.num_prototypes)
    with torch.inference_mode():
        for batch_records in _record_batches(records, patient_batch_size):
            features, mask = _collate_feature_batch(store, batch_records, 0, rng, device)
            outputs = model(features, mask, features_normalized=features_normalized)
            batch_probabilities = outputs["probs"].float().cpu().numpy()
            batch_abundances = outputs["abundance"].float().cpu().numpy()
            assignment = outputs["assignment"].float()
            cell_entropy = -(assignment * torch.log(assignment.clamp_min(1e-8))).sum(dim=2)
            lengths = mask.sum(dim=1).clamp_min(1)
            assignment_entropy = (cell_entropy * mask).sum(dim=1) / lengths
            mean_max_assignment = (assignment.max(dim=2).values * mask).sum(dim=1) / lengths
            hard_assignment = assignment.argmax(dim=2)
            used = (
                F.one_hot(hard_assignment, num_classes=model.num_prototypes).bool()
                & mask.unsqueeze(2)
            ).any(dim=1).sum(dim=1)
            abundance_entropy = -(
                outputs["abundance"].float()
                * torch.log(outputs["abundance"].float().clamp_min(1e-8))
            ).sum(dim=1)
            for index in range(len(batch_records)):
                probabilities.append(batch_probabilities[index])
                abundances.append(batch_abundances[index])
                diagnostics.append(
                    {
                        "assignment_entropy": float(assignment_entropy[index].cpu()),
                        "assignment_entropy_normalized": float(assignment_entropy[index].cpu()) / log_k,
                        "mean_max_assignment": float(mean_max_assignment[index].cpu()),
                        "hard_prototypes_used": float(used[index].cpu()),
                        "abundance_entropy_normalized": float(abundance_entropy[index].cpu()) / log_k,
                        "effective_prototypes": float(torch.exp(abundance_entropy[index]).cpu()),
                        "max_prototype_abundance": float(outputs["abundance"][index].max().cpu()),
                    }
                )
    probability_array = np.asarray(probabilities)
    predictions = _prediction_frame(
        records,
        probabilities,
        classes,
        source_lookup,
        cache,
        split,
        abundances,
        diagnostics,
    )
    metrics = metrics_from_predictions(
        [record.label_id for record in records],
        np.argmax(probability_array, axis=1),
        probability_array,
        classes,
    )
    metrics["num_patients"] = len(records)
    metrics.update(_prototype_geometry(model))
    _append_prototype_diagnostic_means(metrics, predictions)
    return metrics, predictions


def _save_basic_checkpoint(
    path: Path,
    model: CachedFeatureMIL,
    classes: Sequence[str],
    input_dim: int,
    args: object,
    metrics: Dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": list(classes),
            "metrics": metrics,
            "config": {
                "model": "basic_mil",
                "input_dim": input_dim,
                "num_classes": len(classes),
                "dropout": args.dropout,
                "patient_batch_size": int(getattr(args, "patient_batch_size", 1)),
            },
        },
        path,
    )


def _save_prototype_checkpoint(
    path: Path,
    model: PrototypeBase,
    classes: Sequence[str],
    input_dim: int,
    args: object,
    metrics: Dict[str, object],
    model_name: str = "abundance_mil",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": list(classes),
            "metrics": metrics,
            "config": {
                "model": model_name,
                **({"classifier_type": "linear"} if model_name == "prototype_linear_contribution" else {}),
                "input_dim": input_dim,
                "num_classes": len(classes),
                "num_prototypes": args.num_prototypes,
                "prototype_tau": args.prototype_tau,
                "prototype_init": args.prototype_init,
                "proto_hidden_dim": args.proto_hidden_dim,
                "proto_dropout": args.proto_dropout,
                "proto_diversity_weight": args.proto_diversity_weight,
                "proto_sparsity_weight": args.proto_sparsity_weight,
                "patient_batch_size": int(getattr(args, "patient_batch_size", 1)),
            },
        },
        path,
    )


def _append_linear_contributions(
    frame: pd.DataFrame,
    model: PrototypeLinearContributionMIL,
    classes: Sequence[str],
) -> pd.DataFrame:
    """Export per-prototype logit terms for the additive model."""
    prototype_columns = [f"proto_{index}" for index in range(model.num_prototypes)]
    abundance = frame[prototype_columns].to_numpy(dtype=np.float64)
    weights = model.classifier.weight.detach().cpu().numpy().astype(np.float64)
    biases = model.classifier.bias.detach().cpu().numpy().astype(np.float64)
    added_columns: Dict[str, np.ndarray] = {}
    for class_index, class_name in enumerate(classes):
        terms = abundance * weights[class_index][None, :]
        for prototype_index in range(model.num_prototypes):
            added_columns[f"contribution_{class_name}_p{prototype_index + 1}"] = terms[:, prototype_index]
        added_columns[f"bias_{class_name}"] = np.full(len(frame), biases[class_index], dtype=np.float64)
        added_columns[f"logit_{class_name}"] = biases[class_index] + terms.sum(axis=1)
    return pd.concat([frame, pd.DataFrame(added_columns, index=frame.index)], axis=1)


def train_basic_fold(
    cache: Dict[str, object],
    train_records: Sequence[PatientRecord],
    val_records: Sequence[PatientRecord],
    test_records: Sequence[PatientRecord],
    classes: Sequence[str],
    args: object,
    device: torch.device,
    source_lookup: Dict[str, str],
    run_dir: Path,
) -> Dict[str, object]:
    started = time.time()
    weights, logs, analysis = run_dir / "weights", run_dir / "logs", run_dir / "analysis"
    for directory in (weights, logs, analysis):
        directory.mkdir(parents=True, exist_ok=True)
    input_dim = int(next(iter(cache["patients"].values()))["features"].shape[1])
    model = CachedFeatureMIL(input_dim, len(classes), dropout=args.dropout).to(device)
    optimizer, fused_used = _make_adam(model.parameters(), args, device)
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(args.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    grouped, rng = group_by_label(train_records), random.Random(args.seed + 101)
    bag_lengths = {
        record.patient_id: int(cache["patients"][record.patient_id]["features"].shape[0])
        for record in train_records
    }
    if bool(getattr(args, "preload_train_features", True)):
        train_features = _stage_features(cache, train_records, device, normalize=False)
    else:
        train_features = _cache_feature_store(cache)
    patient_batch_size = int(getattr(args, "patient_batch_size", 1))
    history, best_state, best_score = [], None, -float("inf")
    total_optimizer_steps = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        optimizer_steps = 0
        for batch_records in _balanced_epoch_batches(
            grouped,
            rng,
            args.train_bags_per_epoch,
            patient_batch_size,
            bag_lengths if args.bag_size <= 0 else None,
        ):
            target = torch.as_tensor([record.label_id for record in batch_records], dtype=torch.long, device=device)
            features, mask = _collate_feature_batch(train_features, batch_records, args.bag_size, rng, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(features, mask)
                loss = criterion(outputs["logits"], target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_n = len(batch_records)
            totals += torch.stack(
                [
                    loss.detach().double() * batch_n,
                    outputs["pred"].eq(target).sum().double(),
                    loss.new_tensor(float(batch_n), dtype=torch.float64),
                ]
            )
            optimizer_steps += 1
        total_loss, correct, patient_exposures = totals.cpu().tolist()
        total_optimizer_steps += optimizer_steps
        row = {
            "epoch": epoch,
            "loss": total_loss / patient_exposures,
            "train_bag_accuracy": correct / patient_exposures,
            "patient_exposures": int(patient_exposures),
            "optimizer_steps": optimizer_steps,
        }
        if val_records:
            val_metrics, _ = evaluate_basic(
                model,
                cache,
                val_records,
                classes,
                args,
                device,
                source_lookup,
                "val",
                args.seed + 5000 + epoch,
            )
            row.update(
                {f"val_{key}": value for key, value in val_metrics.items() if key not in {"per_class_auc", "confusion_matrix"}}
            )
            if float(val_metrics["macro_f1"]) > best_score:
                best_score, best_state = float(val_metrics["macro_f1"]), copy.deepcopy(model.state_dict())
        history.append(row)

    last_metrics, last_predictions = evaluate_basic(
        model,
        cache,
        test_records,
        classes,
        args,
        device,
        source_lookup,
        "test",
        args.seed + 9000,
    )
    _save_basic_checkpoint(weights / "last_model.pth", model, classes, input_dim, args, last_metrics)
    if best_state is not None:
        model.load_state_dict(best_state)
        metrics, test_predictions = evaluate_basic(
            model,
            cache,
            test_records,
            classes,
            args,
            device,
            source_lookup,
            "test",
            args.seed + 9000,
        )
    else:
        metrics, test_predictions = last_metrics, last_predictions
    metrics.update(
        {
            "model": "basic_mil",
            "seconds": round(time.time() - started, 3),
            "best_val_score": best_score if best_state is not None else float("nan"),
            "optimizer_steps": total_optimizer_steps,
            "patient_exposures": args.epochs * args.train_bags_per_epoch,
            "patient_batch_size": patient_batch_size,
            "fused_adam": fused_used,
        }
    )
    _save_basic_checkpoint(weights / "best_model.pth", model, classes, input_dim, args, metrics)
    test_predictions.to_csv(analysis / "test_predictions.csv", index=False)
    if bool(getattr(args, "export_cell_attention", False)):
        test_features = _stage_features(cache, test_records, device, normalize=False)
        export_basic_cell_attention(
            model,
            cache,
            test_records,
            classes,
            args,
            device,
            source_lookup,
            "test",
            analysis / "test_cell_attention.csv.gz",
            feature_store=test_features,
        )
    pd.DataFrame(history).to_csv(logs / "history.csv", index=False)
    write_json(analysis / "metrics.json", metrics)
    return metrics


def train_prototype_fold(
    cache: Dict[str, object],
    train_records: Sequence[PatientRecord],
    val_records: Sequence[PatientRecord],
    test_records: Sequence[PatientRecord],
    classes: Sequence[str],
    args: object,
    device: torch.device,
    source_lookup: Dict[str, str],
    run_dir: Path,
    model_name: str = "abundance_mil",
) -> Dict[str, object]:
    started = time.time()
    weights, logs, analysis = run_dir / "weights", run_dir / "logs", run_dir / "analysis"
    for directory in (weights, logs, analysis):
        directory.mkdir(parents=True, exist_ok=True)
    input_dim = int(next(iter(cache["patients"].values()))["features"].shape[1])
    model_class = (
        PrototypeLinearContributionMIL
        if model_name == "prototype_linear_contribution"
        else PrototypeAbundanceMIL
    )
    model = model_class(
        input_dim,
        len(classes),
        args.num_prototypes,
        args.prototype_tau,
        args.proto_hidden_dim,
        args.proto_dropout,
    ).to(device)
    initialize_prototypes(model, cache, train_records, args.prototype_init, args.seed)
    init_seconds = time.time() - started
    optimizer, fused_used = _make_adam(model.parameters(), args, device)
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(args.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    grouped, rng = group_by_label(train_records), random.Random(args.seed + 509)
    bag_lengths = {
        record.patient_id: int(cache["patients"][record.patient_id]["features"].shape[0])
        for record in train_records
    }
    # Cosine-normalize immutable encoder features once rather than at every step.
    train_features = _stage_features(cache, train_records, device, normalize=True)
    patient_batch_size = int(getattr(args, "patient_batch_size", 1))
    eval_batch_size = int(getattr(args, "eval_patient_batch_size", 0))
    if eval_batch_size <= 0:
        eval_batch_size = patient_batch_size
    history, best_state, best_score = [], None, -float("inf")
    total_optimizer_steps = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = torch.zeros(6, dtype=torch.float64, device=device)
        optimizer_steps = 0
        for batch_records in _balanced_epoch_batches(
            grouped,
            rng,
            args.train_bags_per_epoch,
            patient_batch_size,
            bag_lengths if args.bag_size <= 0 else None,
        ):
            target = torch.as_tensor([record.label_id for record in batch_records], dtype=torch.long, device=device)
            features, mask = _collate_feature_batch(train_features, batch_records, args.bag_size, rng, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(features, mask, features_normalized=True)
                classification_loss = criterion(outputs["logits"], target)
                diversity_term, entropy_term = model.regularization_terms(outputs["assignment"], mask)
                loss = (
                    classification_loss
                    + args.proto_diversity_weight * diversity_term
                    + args.proto_sparsity_weight * entropy_term
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_n = len(batch_records)
            totals += torch.stack(
                [
                    loss.detach().double() * batch_n,
                    classification_loss.detach().double() * batch_n,
                    diversity_term.detach().double() * batch_n,
                    entropy_term.detach().double() * batch_n,
                    outputs["pred"].eq(target).sum().double(),
                    loss.new_tensor(float(batch_n), dtype=torch.float64),
                ]
            )
            optimizer_steps += 1
        objective, classification, diversity, entropy, correct, patient_exposures = totals.cpu().tolist()
        total_optimizer_steps += optimizer_steps
        row = {
            "epoch": epoch,
            "loss": objective / patient_exposures,
            "classification_loss": classification / patient_exposures,
            "unweighted_diversity_penalty": diversity / patient_exposures,
            "unweighted_assignment_entropy": entropy / patient_exposures,
            "weighted_diversity_penalty": args.proto_diversity_weight * diversity / patient_exposures,
            "weighted_sparsity_penalty": args.proto_sparsity_weight * entropy / patient_exposures,
            "train_bag_accuracy": correct / patient_exposures,
            "patient_exposures": int(patient_exposures),
            "optimizer_steps": optimizer_steps,
        }
        if val_records:
            val_metrics, _ = evaluate_prototype(
                model,
                cache,
                val_records,
                classes,
                device,
                source_lookup,
                "val",
                patient_batch_size=eval_batch_size,
            )
            row.update(
                {f"val_{key}": value for key, value in val_metrics.items() if key not in {"per_class_auc", "confusion_matrix"}}
            )
            if float(val_metrics["macro_f1"]) > best_score:
                best_score, best_state = float(val_metrics["macro_f1"]), copy.deepcopy(model.state_dict())
        history.append(row)

    test_features = _stage_features(cache, test_records, device, normalize=True)
    last_metrics, last_predictions = evaluate_prototype(
        model,
        cache,
        test_records,
        classes,
        device,
        source_lookup,
        "test",
        patient_batch_size=eval_batch_size,
        feature_store=test_features,
        features_normalized=True,
    )
    _save_prototype_checkpoint(weights / "last_model.pth", model, classes, input_dim, args, last_metrics, model_name)
    if best_state is not None:
        model.load_state_dict(best_state)
        metrics, test_predictions = evaluate_prototype(
            model,
            cache,
            test_records,
            classes,
            device,
            source_lookup,
            "test",
            patient_batch_size=eval_batch_size,
            feature_store=test_features,
            features_normalized=True,
        )
    else:
        metrics, test_predictions = last_metrics, last_predictions
    metrics.update(
        {
            "model": model_name,
            "seconds": round(time.time() - started, 3),
            "prototype_init_seconds": round(init_seconds, 3),
            "best_val_score": best_score if best_state is not None else float("nan"),
            "optimizer_steps": total_optimizer_steps,
            "patient_exposures": args.epochs * args.train_bags_per_epoch,
            "patient_batch_size": patient_batch_size,
            "fused_adam": fused_used,
        }
    )
    _save_prototype_checkpoint(weights / "best_model.pth", model, classes, input_dim, args, metrics, model_name)
    if model_name == "prototype_linear_contribution":
        test_predictions = _append_linear_contributions(test_predictions, model, classes)
    test_predictions.to_csv(analysis / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(logs / "history.csv", index=False)
    write_json(analysis / "metrics.json", metrics)

    # Evaluate each split once.  The test frame above is reused, eliminating the
    # duplicate no-validation pass.
    train_predictions = evaluate_prototype(
        model,
        cache,
        train_records,
        classes,
        device,
        source_lookup,
        "train",
        patient_batch_size=eval_batch_size,
        feature_store=train_features,
        features_normalized=True,
    )[1]
    all_rows = [train_predictions]
    if val_records:
        val_features = _stage_features(cache, val_records, device, normalize=True)
        all_rows.append(
            evaluate_prototype(
                model,
                cache,
                val_records,
                classes,
                device,
                source_lookup,
                "val",
                patient_batch_size=eval_batch_size,
                feature_store=val_features,
                features_normalized=True,
            )[1]
        )
    all_rows.append(test_predictions)
    abundance_frame = pd.concat(all_rows, ignore_index=True)
    if model_name == "prototype_linear_contribution":
        abundance_frame = _append_linear_contributions(abundance_frame, model, classes)
    abundance_frame.to_csv(analysis / "prototype_abundance.csv", index=False)
    return metrics
