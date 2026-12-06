"""Frozen ConvNeXt feature extraction, isolated from MIL optimisation."""
from __future__ import annotations

import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .checkpoint_io import load_trusted_checkpoint
from .mil_data import PatientRecord
from .utils import write_json

ImageFile.LOAD_TRUNCATED_IMAGES = True


class PatchDataset(Dataset):
    def __init__(self, rows: Sequence[tuple[str, int, Path, str]], transform: transforms.Compose) -> None:
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.rows[index][2]) as image:
            return self.transform(image.convert("RGB")), index


def _threaded_batches(
    dataset: PatchDataset,
    batch_size: int,
    num_threads: int,
):
    """Yield ordered image batches without Windows DataLoader spawn overhead.

    Pillow/libtiff can very occasionally reject a concurrent TIFF read.  All
    worker futures are allowed to finish, then only failed items are retried
    serially in the main thread.  A genuinely corrupt file still raises.
    """
    with ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix="cellcache") as executor:
        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            futures = [executor.submit(dataset.__getitem__, index) for index in range(start, stop)]
            values: list[tuple[torch.Tensor, int] | None] = [None] * len(futures)
            retry: list[int] = []
            for offset, future in enumerate(futures):
                try:
                    values[offset] = future.result()
                except OSError:
                    retry.append(offset)
            for offset in retry:
                values[offset] = dataset[start + offset]
            if retry:
                print(f"[cache] serially retried {len(retry)} TIFF read(s) in batch starting {start}", flush=True)
            complete = [value for value in values if value is not None]
            if len(complete) != len(values):
                raise RuntimeError("Threaded patch loader produced an incomplete batch.")
            images, indices = zip(*complete)
            yield torch.stack(list(images), dim=0), torch.as_tensor(indices, dtype=torch.long)


def cache_file(model_root: Path, args: object) -> Path:
    name = f"cellclass_convnext_{args.encoder_checkpoint_state}_max{args.max_patches_per_patient}_seed{args.seed}_{args.cache_dtype}.pt"
    return model_root / "feature_cache" / name


def _ensure_timm(local_timm: Path) -> None:
    if local_timm.is_dir() and str(local_timm) not in sys.path:
        sys.path.insert(0, str(local_timm))
    try:
        import timm  # noqa: F401
    except ImportError as exc:
        raise ImportError(f"Cannot import timm; expected local package at {local_timm}") from exc


def load_encoder(args: object, device: torch.device) -> tuple[nn.Module, dict[str, object], dict[str, object]]:
    checkpoint_path = Path(args.encoder_checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Cannot find frozen CellClass encoder checkpoint: {checkpoint_path}")
    _ensure_timm(Path(args.local_timm))
    import timm

    checkpoint = load_trusted_checkpoint(checkpoint_path)
    checkpoint_args = checkpoint.get("args", {})
    classes = checkpoint.get("classes", [])
    model_name = checkpoint_args.get("model", "convnext_small.fb_in22k_ft_in1k")
    model = timm.create_model(model_name, pretrained=False, num_classes=len(classes))
    state_key = args.encoder_checkpoint_state if args.encoder_checkpoint_state in checkpoint else "model"
    model.load_state_dict(checkpoint[state_key], strict=True)
    model.to(device).eval()
    return model, checkpoint.get("data_config", {}), {
        "checkpoint_path": str(checkpoint_path), "checkpoint_state": state_key, "model_name": model_name,
        "classes": classes, "epoch": checkpoint.get("epoch"), "best_metric": checkpoint.get("best_metric"),
    }


def _transform(data_config: dict[str, object]) -> transforms.Compose:
    input_size = data_config.get("input_size", [3, 224, 224])
    size = int(input_size[-1]) if isinstance(input_size, (list, tuple)) else 224
    return transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize(mean=data_config.get("mean", [0.485, 0.456, 0.406]), std=data_config.get("std", [0.229, 0.224, 0.225])),
    ])


def _sample_rows(records: Sequence[PatientRecord], max_patches: int, seed: int) -> dict[str, list[tuple[str, int, Path, str]]]:
    rng = random.Random(seed)
    result = {}
    for record in records:
        paths = list(record.patch_paths)
        selected = sorted(rng.sample(range(len(paths)), max_patches)) if max_patches > 0 and len(paths) > max_patches else list(range(len(paths)))
        result[record.patient_id] = [(record.patient_id, local_index, paths[index], paths[index].name) for local_index, index in enumerate(selected)]
    return result


@torch.inference_mode()
def build_feature_cache(records: Sequence[PatientRecord], classes: Sequence[str], args: object, device: torch.device, model_root: Path) -> Dict[str, object]:
    if getattr(args, "cache_cellclass_predictions", False):
        raise ValueError("Automatic cell-level classification was removed on 2026-10-22; only frozen embeddings may be cached.")
    path = cache_file(model_root, args)
    if path.is_file() and not args.force_cache:
        print(f"load_feature_cache={path}")
        return load_trusted_checkpoint(path)
    encoder, data_config, metadata = load_encoder(args, device)
    rows_by_patient = _sample_rows(records, args.max_patches_per_patient, args.seed)
    rows = [row for patient_rows in rows_by_patient.values() for row in patient_rows]
    dataset = PatchDataset(rows, _transform(data_config))
    encoder_threads = int(getattr(args, "encoder_threads", 0))
    if encoder_threads > 0:
        loader = _threaded_batches(dataset, args.encoder_batch_size, encoder_threads)
        num_batches = (len(dataset) + args.encoder_batch_size - 1) // args.encoder_batch_size
        print(f"[cache] threaded TIFF loader: threads={encoder_threads} batches={num_batches}", flush=True)
    else:
        loader = DataLoader(
            dataset,
            batch_size=args.encoder_batch_size,
            shuffle=False,
            num_workers=args.encoder_workers,
            pin_memory=device.type == "cuda" and args.encoder_workers > 0,
        )
        num_batches = len(loader)
    features: list[np.ndarray | None] = [None] * len(rows)
    started = time.time()
    for batch_index, (images, indices) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=bool(args.amp) and device.type == "cuda"):
            encoded = encoder.forward_features(images)
            outputs = encoder.forward_head(encoded, pre_logits=True)
        array = outputs.detach().cpu().numpy().astype(np.float32)
        for offset, index in enumerate(indices.numpy().tolist()):
            features[index] = array[offset]
        if batch_index == 1 or batch_index % 25 == 0 or batch_index == num_batches:
            print(
                f"encoded_cells={min(batch_index * args.encoder_batch_size, len(rows))}/{len(rows)} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    cursor, patients = 0, {}
    for record in records:
        patient_rows = rows_by_patient[record.patient_id]
        count = len(patient_rows)
        block = np.stack(features[cursor: cursor + count]).astype(np.float32)
        cursor += count
        tensor = torch.from_numpy(block).half() if args.cache_dtype == "float16" else torch.from_numpy(block)
        entry = {
            "features": tensor,
            "label": record.label,
            "label_id": record.label_id,
            "patch_names": [row[3] for row in patient_rows],
            "num_all_patches": len(record.patch_paths),
        }
        patients[record.patient_id] = entry
    cache = {
        "metadata": {
            "feature_dim": int(next(iter(patients.values()))["features"].shape[1]),
            "num_patients": len(records),
            "num_cells": len(rows),
            "classes": list(classes),
            "max_patches_per_patient": args.max_patches_per_patient,
            "cache_dtype": args.cache_dtype,
            "cellclass_probabilities_cached": False,
            **metadata,
        },
        "patients": patients,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    write_json(path.with_suffix(".json"), cache["metadata"])
    print(f"saved_feature_cache={path}", flush=True)
    return cache
