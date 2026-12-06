"""Shared command-line runner for standard and nested patient-level CV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from .checkpoint_io import load_trusted_checkpoint
from .feature_cache import build_feature_cache
from .mil_data import build_patient_records, build_patient_records_from_feature_cache, load_precomputed_folds_csv
from .nested_cv import run_nested_cv
from .trainers import train_basic_fold, train_prototype_fold
from .utils import count_by_label, label_sources, make_internal_folds, resolve_device, set_seed, summary_table, write_fold_assignments, write_json


def parse_args(model: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Five-fold frozen-ConvNeXt {model} training and test; no visualization is generated.")
    parser.add_argument("--patch-root", type=Path, default=None)
    parser.add_argument("--labels", "--label-csv", dest="labels", type=Path, required=True)
    parser.add_argument("--fold-csv", type=Path, required=True, help="Precomputed all-fold assignment CSV.")
    parser.add_argument("--source-column", type=int, default=3)
    parser.add_argument("--label-mode", choices=["auto5", "column", "subtype5"], default="column")
    parser.add_argument("--label-column", type=int, default=1)
    parser.add_argument("--subtype-column", type=int, default=2)
    parser.add_argument("--class-order", default="AML,APL,ALL,CLL,CML")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--experiment-name", default=f"convnext_internal_5fold_{model}")
    parser.add_argument("--cellclass-root", type=Path, default=None)
    parser.add_argument("--encoder-checkpoint", "--cellclass-checkpoint", dest="encoder_checkpoint", type=Path, default=None)
    parser.add_argument("--encoder-checkpoint-state", choices=["model_ema", "model"], default="model_ema")
    parser.add_argument("--local-timm", type=Path, default=None)
    parser.add_argument("--encoder-batch-size", type=int, default=128)
    parser.add_argument("--encoder-workers", type=int, default=0)
    parser.add_argument("--cache-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--cached-feature-file", type=Path, default=None, help="Reuse a validated cache and skip image enumeration/encoding.")
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--cv-mode", choices=["standard", "nested"], default="standard")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=2026, help="Fixed patient-split seed shared across training seeds.")
    parser.add_argument("--k-candidates", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16, 24, 32])
    parser.add_argument("--selection-metric", choices=["macro_f1", "accuracy", "auroc"], default="macro_f1")
    parser.add_argument("--selection-tolerance", type=float, default=0.0)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--max-patches-per-patient", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--train-bags-per-epoch", type=int, default=300)
    parser.add_argument("--bag-size", type=int, default=64)
    parser.add_argument("--eval-repeats", type=int, default=5)
    parser.add_argument("--val-eval-repeats", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-prototypes", type=int, default=8)
    parser.add_argument("--prototype-tau", type=float, default=0.1)
    parser.add_argument("--prototype-init", choices=["random", "kmeans"], default="random")
    parser.add_argument("--proto-hidden-dim", type=int, default=128)
    parser.add_argument(
        "--patient-batch-size",
        "--prototype-batch-size",
        dest="patient_batch_size",
        type=int,
        default=1,
        help="Patients per optimizer step; padded cells are masked. The old option name remains an alias.",
    )
    parser.add_argument(
        "--eval-patient-batch-size",
        type=int,
        default=0,
        help="Patients per evaluation batch; 0 uses --patient-batch-size.",
    )
    parser.add_argument(
        "--preload-train-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage frozen training embeddings on the selected device once per fold.",
    )
    parser.add_argument(
        "--fused-adam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA fused Adam when supported, with an automatic ordinary-Adam fallback.",
    )
    parser.add_argument("--proto-dropout", type=float, default=0.25)
    parser.add_argument("--proto-diversity-weight", type=float, default=0.0)
    parser.add_argument("--proto-sparsity-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    root = args.output_root.absolute() / args.experiment_name
    return root, root / "01_model_artifacts", root / "02_data_tables"


def run(model: str, argv: Sequence[str] | None = None) -> None:
    args = parse_args(model, argv)
    if args.patient_batch_size < 1:
        raise ValueError("--patient-batch-size must be >= 1")
    if args.eval_patient_batch_size < 0:
        raise ValueError("--eval-patient-batch-size must be >= 0")
    if not args.cached_feature_file and (args.patch_root is None or args.encoder_checkpoint is None or args.local_timm is None):
        raise ValueError("--patch-root, --encoder-checkpoint, and --local-timm are required when no feature cache is supplied")
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    classes_requested = [item.strip() for item in args.class_order.split(",") if item.strip()]
    if args.cached_feature_file:
        cache = load_trusted_checkpoint(args.cached_feature_file)
        records, classes, label_mode = build_patient_records_from_feature_cache(cache, classes_requested)
    else:
        records, classes, label_mode = build_patient_records(args.patch_root, args.labels, args.label_mode, args.label_column, args.subtype_column, classes_requested)
    root, model_root, table_root = _paths(args)
    source_lookup = label_sources(args.labels, args.source_column)
    if args.cv_mode == "nested":
        run_nested_cv(cache, records, classes, args, device, source_lookup, root)
        return

    fold_ids, folds = load_precomputed_folds_csv(args.fold_csv, records, args.folds)
    if args.max_folds:
        fold_ids, folds = fold_ids[: args.max_folds], folds[: args.max_folds]
    write_fold_assignments(table_root / "fold_assignments.csv", folds, source_lookup)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"model": model, "classes": classes, "label_mode": label_mode, "class_counts": count_by_label(records, classes), "fold_ids": fold_ids})
    write_json(table_root / "run_config.json", config); write_json(model_root / "run_config.json", config)
    if args.dry_run:
        print(f"dry_run_ok experiment_root={root}")
        return
    if not args.cached_feature_file:
        cache = build_feature_cache(records, classes, args, device, model_root)
    rows = []
    for fold_id, (train, val, test) in zip(fold_ids, folds):
        fold_args = argparse.Namespace(**{**vars(args), "seed": args.seed + fold_id * 1000})
        # Make every fold reproducible in isolation, including after resume.
        set_seed(fold_args.seed)
        fold_dir = model_root / f"fold_{fold_id}" / model
        print(f"=== fold {fold_id}/{len(fold_ids)}: {model} ===")
        if model == "basic_mil":
            metrics = train_basic_fold(cache, train, val, test, classes, fold_args, device, source_lookup, fold_dir)
        elif model == "abundance_mil":
            metrics = train_prototype_fold(cache, train, val, test, classes, fold_args, device, source_lookup, fold_dir)
        elif model == "prototype_linear_contribution":
            metrics = train_prototype_fold(
                cache,
                train,
                val,
                test,
                classes,
                fold_args,
                device,
                source_lookup,
                fold_dir,
                model_name="prototype_linear_contribution",
            )
        else:
            raise ValueError(f"Unknown MIL model: {model}")
        metrics["fold"] = fold_id; rows.append(metrics)
    columns = [
        "fold", "model", "accuracy", "balanced_accuracy", "macro_f1", "macro_auc",
        "num_patients", "seconds", "best_val_score", "optimizer_steps",
        "patient_exposures", "patient_batch_size", "fused_adam",
    ]
    prototype_columns = [
        "prototype_diversity_penalty", "prototype_mean_abs_cosine",
        "prototype_mean_cosine", "prototype_max_abs_cosine",
        "mean_assignment_entropy", "mean_assignment_entropy_normalized",
        "mean_max_assignment", "mean_hard_prototypes_used",
        "mean_abundance_entropy_normalized", "mean_effective_prototypes",
        "mean_max_prototype_abundance",
    ]
    columns.extend(column for column in prototype_columns if column in rows[0])
    summary = pd.DataFrame(rows)[columns]
    summary.to_csv(model_root / "summary_metrics.csv", index=False); summary.to_csv(table_root / "summary_metrics.csv", index=False)
    mean = summary_table(rows)
    mean.to_csv(model_root / "summary_metrics_by_model.csv", index=False); mean.to_csv(table_root / "summary_metrics_by_model.csv", index=False)
    write_json(root / "finished.json", {"status": "completed", "model": model, "completed_folds": fold_ids, "feature_cache": str(model_root / "feature_cache"), "summary_metrics": str(model_root / "summary_metrics.csv")})
    print(f"completed={root}")
