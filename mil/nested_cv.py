"""Leakage-safe patient-level nested CV for the linear prototype MIL model."""
from __future__ import annotations

import tempfile
import hashlib
import json
from argparse import Namespace
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

from .mil_data import PatientRecord
from .trainers import train_prototype_fold
from .utils import make_internal_folds, metrics_from_predictions, set_seed, write_json


def _patient_ids(records: Sequence[PatientRecord]) -> set[str]:
    return {record.patient_id for record in records}


def _assert_disjoint(left: Sequence[PatientRecord], right: Sequence[PatientRecord], message: str) -> None:
    overlap = _patient_ids(left).intersection(_patient_ids(right))
    if overlap:
        preview = ", ".join(sorted(overlap)[:5])
        raise AssertionError(f"Patient leakage: {message}; overlap={preview}")


def _assert_partition(
    train: Sequence[PatientRecord],
    val: Sequence[PatientRecord],
    test: Sequence[PatientRecord],
    expected: set[str],
    message: str,
) -> None:
    _assert_disjoint(train, val, f"{message}: train vs val")
    _assert_disjoint(train, test, f"{message}: train vs test")
    _assert_disjoint(val, test, f"{message}: val vs test")
    observed = _patient_ids(train) | _patient_ids(val) | _patient_ids(test)
    if observed != expected:
        raise AssertionError(
            f"Patient leakage or omission: {message}; "
            f"missing={len(expected - observed)}, extra={len(observed - expected)}"
        )


def _scalar_metrics(metrics: Dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in metrics.items()
        if key in {"accuracy", "balanced_accuracy", "macro_f1", "macro_auc"}
    }


def _selection_score(metrics: Dict[str, object], metric: str) -> float:
    key = {"macro_f1": "macro_f1", "accuracy": "accuracy", "auroc": "macro_auc"}[metric]
    value = float(metrics[key])
    if not np.isfinite(value):
        raise ValueError(f"Selection metric {metric} is undefined for an inner fold")
    return value


def _write_inner_split_table(path: Path, splits, outer_fold: int, seed: int) -> None:
    rows = []
    for inner_fold, (train, val, _unused_test) in enumerate(splits, 1):
        for split_name, subset in (("inner_train", train), ("inner_val", val)):
            for record in subset:
                rows.append({
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "split": split_name,
                    "patient_id": record.patient_id,
                    "true_label": record.label,
                })
    pd.DataFrame(rows).to_csv(path, index=False)


def _calculate_oof_summary(frame: pd.DataFrame, classes: Sequence[str]) -> dict[str, object]:
    class_to_id = {name: index for index, name in enumerate(classes)}
    y_true = frame["true_label"].map(class_to_id).to_numpy(dtype=int)
    y_pred = frame["pred_label"].map(class_to_id).to_numpy(dtype=int)
    probabilities = frame[[f"prob_{name}" for name in classes]].to_numpy(dtype=float)
    summary = metrics_from_predictions(y_true, y_pred, probabilities, classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(classes)), zero_division=0
    )
    summary["weighted_f1"] = float(np.average(f1, weights=support))
    summary["per_class"] = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(classes)
    }
    summary["num_patients"] = int(frame["patient_id"].nunique())
    return summary


def _aggregate_seed_outputs(nested_root: Path, classes: Sequence[str]) -> None:
    seed_summaries = []
    selection_tables = []
    for seed_dir in sorted(nested_root.glob("seed_*")):
        prediction_path = seed_dir / "nested_oof_predictions.csv"
        if not prediction_path.is_file():
            continue
        predictions = pd.read_csv(prediction_path)
        summary = _calculate_oof_summary(predictions, classes)
        write_json(seed_dir / "nested_summary.json", summary)
        seed_summaries.append({"seed": int(seed_dir.name.split("_")[-1]), **summary})
        selection_path = seed_dir / "k_selection_summary.csv"
        if selection_path.is_file():
            selection_tables.append(pd.read_csv(selection_path))
    if selection_tables:
        pd.concat(selection_tables, ignore_index=True).to_csv(nested_root / "k_selection_summary.csv", index=False)
    if not seed_summaries:
        return
    metric_keys = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_auc")
    means = {
        key: float(np.nanmean([float(item[key]) for item in seed_summaries]))
        for key in metric_keys
    }
    stds = {
        key: float(np.nanstd([float(item[key]) for item in seed_summaries], ddof=1))
        if len(seed_summaries) > 1 else 0.0
        for key in metric_keys
    }
    write_json(nested_root / "overall_summary.json", {
        "seed_count": len(seed_summaries),
        "statistical_unit": "patient; seeds are repeated runs, not independent patients",
        "mean_across_seeds": means,
        "std_across_seeds": stds,
        "per_seed": seed_summaries,
    })


def run_nested_cv(
    cache: dict,
    records: Sequence[PatientRecord],
    classes: Sequence[str],
    args: Namespace,
    device: torch.device,
    source_lookup: Dict[str, str],
    experiment_root: Path,
) -> None:
    """Select K only within each outer-train partition, then score its test once."""
    if args.outer_folds < 2 or args.inner_folds < 2:
        raise ValueError("Nested CV requires --outer-folds >= 2 and --inner-folds >= 2")
    if args.max_folds < 0:
        raise ValueError("--max-folds must be >= 0")
    if args.selection_tolerance < 0:
        raise ValueError("--selection-tolerance must be >= 0")
    candidates = sorted(set(int(value) for value in args.k_candidates))
    if not candidates or candidates[0] < 1:
        raise ValueError("--k-candidates must contain positive prototype counts")
    if len(records) != len(_patient_ids(records)):
        raise AssertionError("MIL records must contain exactly one record per patient")

    seed = int(args.seed)
    split_seed = int(args.split_seed)
    nested_root = experiment_root / "nested"
    seed_root = nested_root / f"seed_{seed:03d}"
    seed_root.mkdir(parents=True, exist_ok=True)
    expected_ids = _patient_ids(records)
    outer_splits_all = make_internal_folds(records, args.outer_folds, 0.0, split_seed)
    if args.max_folds:
        outer_splits_all = outer_splits_all[: args.max_folds]
    planned_outer_test_ids: set[str] = set()
    for outer_fold, (outer_train, empty_outer_val, outer_test) in enumerate(outer_splits_all, 1):
        if empty_outer_val:
            raise AssertionError("Generated nested outer split unexpectedly contains validation patients")
        _assert_partition(outer_train, [], outer_test, expected_ids, f"outer fold {outer_fold}")
        test_ids = _patient_ids(outer_test)
        overlap = planned_outer_test_ids.intersection(test_ids)
        if overlap:
            raise AssertionError(f"Patient appears in multiple outer-test folds: {sorted(overlap)[:5]}")
        planned_outer_test_ids.update(test_ids)
    if len(outer_splits_all) == args.outer_folds and planned_outer_test_ids != expected_ids:
        raise AssertionError("Outer-test folds do not cover every patient exactly once")
    fold_assignment_rows = []
    outer_predictions = []
    selection_summaries = []

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update({
        "model": "prototype_linear_contribution",
        "classes": list(classes),
        "cv_mode": "nested",
        "split_seed": split_seed,
    })
    config_fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    fingerprint_path = seed_root / "run_config_fingerprint.txt"
    if fingerprint_path.is_file():
        saved_fingerprint = fingerprint_path.read_text(encoding="utf-8").strip()
        if saved_fingerprint != config_fingerprint:
            raise ValueError(
                f"Cannot resume {seed_root}: training configuration differs from the saved run. "
                "Choose a new --experiment-prefix."
            )
    else:
        fingerprint_path.write_text(config_fingerprint, encoding="utf-8")
    write_json(seed_root / "run_config.json", config)

    for outer_fold, (outer_train, empty_outer_val, outer_test) in enumerate(outer_splits_all, 1):
        if empty_outer_val:
            raise AssertionError("Generated nested outer split unexpectedly contains validation patients")
        _assert_partition(outer_train, [], outer_test, expected_ids, f"outer fold {outer_fold}")
        fold_root = seed_root / f"outer_fold_{outer_fold}"
        fold_root.mkdir(parents=True, exist_ok=True)
        for split_name, subset in (("outer_train", outer_train), ("outer_test", outer_test)):
            for record in subset:
                fold_assignment_rows.append({
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "split": split_name,
                    "patient_id": record.patient_id,
                    "true_label": record.label,
                })

        inner_splits = make_internal_folds(
            outer_train,
            args.inner_folds,
            0.0,
            split_seed + outer_fold * 10007,
        )
        _write_inner_split_table(fold_root / "inner_fold_assignments.csv", inner_splits, outer_fold, seed)
        for inner_fold, (inner_train, empty_inner_val, inner_val) in enumerate(inner_splits, 1):
            if empty_inner_val:
                raise AssertionError("Generated nested inner split unexpectedly contains validation patients")
            _assert_partition(inner_train, inner_val, [], _patient_ids(outer_train), f"inner fold {inner_fold}")
            _assert_disjoint(inner_train, outer_test, "outer-test patient entered inner training")
            _assert_disjoint(inner_val, outer_test, "outer-test patient entered inner validation")

        if args.dry_run:
            plan_rows = [
                {
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "K": candidate_k,
                    "inner_fold": inner_fold,
                    "selection_metric": args.selection_metric,
                    "n_inner_train": len(inner_train),
                    "n_inner_val": len(inner_val),
                }
                for candidate_k in candidates
                for inner_fold, (inner_train, _empty_inner_val, inner_val) in enumerate(inner_splits, 1)
            ]
            pd.DataFrame(plan_rows).to_csv(fold_root / "inner_selection_plan.csv", index=False)
            write_json(fold_root / "selected_k.json", {
                "status": "dry_run_only",
                "message": "No K is selected until the inner models are trained and evaluated.",
            })
            continue

        progress_path = fold_root / "inner_selection_progress.csv"
        if progress_path.is_file():
            inner_rows = pd.read_csv(progress_path).to_dict(orient="records")
        else:
            inner_rows = []
        completed_keys = {
            (int(row["K"]), int(row["inner_fold"]))
            for row in inner_rows
        }
        if len(completed_keys) != len(inner_rows):
            raise ValueError(f"Duplicate K/inner-fold rows in resumable progress file: {progress_path}")
        invalid_keys = completed_keys.difference(
            (candidate_k, inner_fold)
            for candidate_k in candidates
            for inner_fold in range(1, len(inner_splits) + 1)
        )
        if invalid_keys:
            raise ValueError(f"Unexpected K/inner-fold rows in progress file {progress_path}: {sorted(invalid_keys)[:5]}")
        total_inner_fits = len(candidates) * len(inner_splits)
        for candidate_k in candidates:
            for inner_fold, (inner_train, _empty_inner_val, inner_val) in enumerate(inner_splits, 1):
                fit_key = (candidate_k, inner_fold)
                if fit_key in completed_keys:
                    continue
                print(
                    f"inner_fit_start seed={seed} outer={outer_fold}/{args.outer_folds} "
                    f"K={candidate_k} inner={inner_fold}/{args.inner_folds} "
                    f"completed={len(completed_keys)}/{total_inner_fits}",
                    flush=True,
                )
                fit_args = Namespace(**vars(args))
                fit_args.num_prototypes = candidate_k
                # All candidates share the same patient splits and per-fold seed.
                fit_args.seed = seed + outer_fold * 1000 + inner_fold
                set_seed(fit_args.seed)
                with tempfile.TemporaryDirectory(prefix="v12_nested_inner_") as temp_dir:
                    metrics = train_prototype_fold(
                        cache,
                        inner_train,
                        [],
                        inner_val,
                        classes,
                        fit_args,
                        device,
                        source_lookup,
                        Path(temp_dir),
                        model_name="prototype_linear_contribution",
                    )
                row = {
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "K": candidate_k,
                    "inner_fold": inner_fold,
                    **_scalar_metrics(metrics),
                    "selection_metric": args.selection_metric,
                    "selection_score": _selection_score(metrics, args.selection_metric),
                    "n_inner_train": len(inner_train),
                    "n_inner_val": len(inner_val),
                }
                inner_rows.append(row)
                completed_keys.add(fit_key)
                progress_tmp = progress_path.with_suffix(".csv.tmp")
                pd.DataFrame(inner_rows).sort_values(["K", "inner_fold"]).to_csv(progress_tmp, index=False)
                progress_tmp.replace(progress_path)
                print(
                    f"inner_fit_done seed={seed} outer={outer_fold}/{args.outer_folds} "
                    f"K={candidate_k} inner={inner_fold}/{args.inner_folds} "
                    f"score={row['selection_score']:.6f} completed={len(completed_keys)}/{total_inner_fits}",
                    flush=True,
                )
        if len(completed_keys) != total_inner_fits:
            raise RuntimeError(
                f"Inner CV incomplete for outer fold {outer_fold}: "
                f"{len(completed_keys)}/{total_inner_fits} fits are saved in {progress_path}"
            )

        selection = pd.DataFrame(inner_rows)
        means = selection.groupby("K")["selection_score"].agg(["mean", "std"]).reset_index()
        means = means.rename(columns={"mean": "inner_mean_selection_score", "std": "inner_std_selection_score"})
        best_score = float(means["inner_mean_selection_score"].max())
        eligible = means.loc[
            means["inner_mean_selection_score"] >= best_score - args.selection_tolerance, "K"
        ]
        selected_k = int(eligible.min())
        selection = selection.merge(means, on="K", how="left")
        selection["selected_K"] = selection["K"].eq(selected_k)
        selection.to_csv(fold_root / "inner_selection.csv", index=False)

        selected_summary = means.loc[means["K"] == selected_k].iloc[0]
        selection_record = {
            "seed": seed,
            "outer_fold": outer_fold,
            "selected_K": selected_k,
            "selection_metric": args.selection_metric,
            "split_seed": split_seed,
            "inner_mean_selection_score": float(selected_summary["inner_mean_selection_score"]),
            "inner_std_selection_score": float(selected_summary["inner_std_selection_score"]),
            "selection_tolerance": float(args.selection_tolerance),
            "n_outer_train": len(outer_train),
            "n_outer_test": len(outer_test),
        }
        write_json(fold_root / "selected_k.json", selection_record)
        selection_summaries.append(selection_record)

        saved_outer_prediction_path = fold_root / "outer_predictions.csv"
        saved_checkpoint_path = fold_root / "checkpoint" / "weights" / "best_model.pth"
        if saved_outer_prediction_path.is_file() and saved_checkpoint_path.is_file():
            predictions = pd.read_csv(saved_outer_prediction_path)
            if not predictions["selected_K"].eq(selected_k).all():
                raise ValueError(f"Saved outer predictions do not match selected K in {saved_outer_prediction_path}")
            if _patient_ids(outer_test) != set(predictions["patient_id"].astype(str)):
                raise AssertionError(f"Saved outer predictions do not match outer-test patients in fold {outer_fold}")
            outer_predictions.append(predictions)
            print(f"outer_refit_reused seed={seed} outer={outer_fold} K={selected_k}", flush=True)
            continue

        final_args = Namespace(**vars(args))
        final_args.num_prototypes = selected_k
        final_args.seed = seed + outer_fold * 1000 + 999
        set_seed(final_args.seed)
        # The final model sees every outer-train patient; outer-test is evaluated once.
        outer_metrics = train_prototype_fold(
            cache,
            outer_train,
            [],
            outer_test,
            classes,
            final_args,
            device,
            source_lookup,
            fold_root / "checkpoint",
            model_name="prototype_linear_contribution",
        )
        prediction_path = fold_root / "checkpoint" / "analysis" / "test_predictions.csv"
        predictions = pd.read_csv(prediction_path)
        if predictions["patient_id"].duplicated().any():
            raise AssertionError(f"Duplicate outer-test patients in {prediction_path}")
        if _patient_ids(outer_test) != set(predictions["patient_id"].astype(str)):
            raise AssertionError(f"Outer-test prediction patient mismatch in fold {outer_fold}")
        predictions = predictions.rename(columns={"pred_label": "pred_label"})
        predictions["seed"] = seed
        predictions["outer_fold"] = outer_fold
        predictions["selected_K"] = selected_k
        predictions["outer_accuracy"] = float(outer_metrics["accuracy"])
        predictions["outer_macro_f1"] = float(outer_metrics["macro_f1"])
        predictions["outer_macro_auc"] = float(outer_metrics["macro_auc"])
        predictions.to_csv(fold_root / "outer_predictions.csv", index=False)
        outer_predictions.append(predictions)

    assignments = pd.DataFrame(fold_assignment_rows)
    assignments.to_csv(seed_root / "outer_fold_assignments.csv", index=False)
    if args.dry_run:
        write_json(seed_root / "dry_run.json", {
            "status": "dry_run_ok",
            "outer_folds_planned": len(outer_splits_all),
            "inner_folds": args.inner_folds,
            "split_seed": split_seed,
            "k_candidates": candidates,
            "selection_metric": args.selection_metric,
            "patient_leakage_checks": "passed",
        })
        print(
            f"nested_dry_run_ok seed={seed} outer_folds={len(outer_splits_all)} "
            f"inner_folds={args.inner_folds} split_seed={split_seed} candidates={candidates} output={seed_root}",
            flush=True,
        )
        return
    if not outer_predictions:
        raise RuntimeError("Nested CV produced no outer folds")
    predictions = pd.concat(outer_predictions, ignore_index=True)
    if predictions["patient_id"].duplicated().any():
        raise AssertionError("A patient received more than one outer-test prediction in this seed")
    if len(outer_splits_all) == args.outer_folds and set(predictions["patient_id"].astype(str)) != expected_ids:
        raise AssertionError("Pooled outer OOF predictions do not cover every patient exactly once")
    predictions.to_csv(seed_root / "nested_oof_predictions.csv", index=False)
    pd.DataFrame(selection_summaries).to_csv(seed_root / "k_selection_summary.csv", index=False)
    seed_summary = _calculate_oof_summary(predictions, classes)
    write_json(seed_root / "nested_summary.json", seed_summary)
    _aggregate_seed_outputs(nested_root, classes)
    print(
        f"nested_cv_complete seed={seed} outer_folds={len(outer_splits_all)} "
        f"inner_folds={args.inner_folds} candidates={candidates} "
        f"oof_patients={len(predictions)} output={seed_root}",
        flush=True,
    )
