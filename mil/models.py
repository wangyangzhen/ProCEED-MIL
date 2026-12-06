"""Basic MIL and prototype-abundance MIL models."""
from __future__ import annotations

import random
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans


def _as_patient_batch(
    features: torch.Tensor,
    cell_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return ``[B, N, D]`` features, ``[B, N]`` mask and single-bag flag."""
    single_bag = features.ndim == 2
    if single_bag:
        features = features.unsqueeze(0)
    if features.ndim != 3:
        raise ValueError(f"Expected [cells, features] or [batch, cells, features], got {tuple(features.shape)}")

    batch_size, num_cells = features.shape[:2]
    if cell_mask is None:
        cell_mask = torch.ones((batch_size, num_cells), dtype=torch.bool, device=features.device)
    else:
        if single_bag and cell_mask.ndim == 1:
            cell_mask = cell_mask.unsqueeze(0)
        if tuple(cell_mask.shape) != (batch_size, num_cells):
            raise ValueError(
                f"cell_mask must have shape {(batch_size, num_cells)}, got {tuple(cell_mask.shape)}"
            )
        cell_mask = cell_mask.to(device=features.device, dtype=torch.bool)
    if not bool(cell_mask.any(dim=1).all()):
        raise ValueError("Every patient bag must contain at least one real cell.")
    return features, cell_mask, single_bag


class GatedAttentionMILHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, num_classes: int) -> None:
        super().__init__()
        self.feature_fc = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.attention_a = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        self.attention_b = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid())
        self.attention_c = nn.Linear(attention_dim, num_classes)
        self.classifiers = nn.ModuleList(nn.Linear(hidden_dim, 1) for _ in range(num_classes))
        self.num_classes = num_classes

    def forward(
        self,
        features: torch.Tensor,
        cell_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features, cell_mask, single_bag = _as_patient_batch(features, cell_mask)
        h = self.feature_fc(features)
        attention_raw = self.attention_c(self.attention_a(h) * self.attention_b(h))
        attention_scores = attention_raw.transpose(1, 2).masked_fill(~cell_mask.unsqueeze(1), -torch.inf)
        attention = F.softmax(attention_scores, dim=2)
        bag_features = torch.bmm(attention, h)
        logits = torch.cat(
            [classifier(bag_features[:, class_idx, :]) for class_idx, classifier in enumerate(self.classifiers)],
            dim=1,
        )
        if single_bag:
            return logits, attention[0], attention_raw[0]
        return logits, attention, attention_raw


class CachedFeatureMIL(nn.Module):
    """Frozen-CNN embedding version of the class-specific gated-attention MIL."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        projection_dim: int = 1024,
        hidden_dim: int = 512,
        attention_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, projection_dim), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.projection = nn.Sequential(*layers)
        self.mil_head = GatedAttentionMILHead(projection_dim, hidden_dim, attention_dim, num_classes)

    def forward(
        self,
        features: torch.Tensor,
        cell_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        projected = self.projection(features)
        logits, attention, attention_raw = self.mil_head(projected, cell_mask)
        return {
            "logits": logits,
            "probs": F.softmax(logits, dim=1),
            "pred": torch.argmax(logits, dim=1),
            "attention": attention,
            "attention_raw": attention_raw,
        }


class PrototypeBase(nn.Module):
    def __init__(self, input_dim: int, num_prototypes: int, prototype_tau: float) -> None:
        super().__init__()
        if prototype_tau <= 0:
            raise ValueError("prototype_tau must be > 0")
        self.input_dim = input_dim
        self.num_prototypes = num_prototypes
        self.prototype_tau = prototype_tau
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, input_dim) * 0.02)

    def prototype_summary(
        self,
        z: torch.Tensor,
        cell_mask: torch.Tensor | None = None,
        features_normalized: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return abundance, assignment and similarity without unused centroids."""
        z, cell_mask, single_bag = _as_patient_batch(z, cell_mask)
        normalized_z = z if features_normalized else F.normalize(z, dim=2)
        normalized_prototypes = F.normalize(self.prototypes, dim=1)
        similarity = normalized_z @ normalized_prototypes.t()
        assignment = F.softmax(similarity / self.prototype_tau, dim=2)
        assignment = assignment * cell_mask.unsqueeze(2)
        similarity = similarity * cell_mask.unsqueeze(2)
        abundance = assignment.sum(dim=1) / cell_mask.sum(dim=1, keepdim=True).to(assignment.dtype)
        if single_bag:
            return abundance[0], assignment[0], similarity[0]
        return abundance, assignment, similarity

    def regularization_terms(
        self,
        assignment: torch.Tensor,
        cell_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return diversity and patient-balanced entropy terms.

        Diversity averages all K² entries after zeroing the diagonal. Entropy
        is averaged within each patient and then across patients.
        """
        # Keep the two regularizers in float32 even when the classifier forward
        # uses AMP.  In float16, the 1e-8 entropy floor would underflow to zero.
        with torch.autocast(device_type=self.prototypes.device.type, enabled=False):
            normalized_prototypes = F.normalize(self.prototypes.float(), dim=1)
            prototype_similarity = normalized_prototypes @ normalized_prototypes.t()
            eye = torch.eye(self.num_prototypes, dtype=torch.bool, device=prototype_similarity.device)
            diversity = prototype_similarity.masked_fill(eye, 0.0).pow(2).mean()

        single_bag = assignment.ndim == 2
        if single_bag:
            assignment = assignment.unsqueeze(0)
        if assignment.ndim != 3:
            raise ValueError(f"Expected assignment [N, K] or [B, N, K], got {tuple(assignment.shape)}")
        if cell_mask is None:
            cell_mask = assignment.sum(dim=2) > 0
        elif single_bag and cell_mask.ndim == 1:
            cell_mask = cell_mask.unsqueeze(0)
        cell_mask = cell_mask.to(device=assignment.device, dtype=torch.bool)
        assignment_float = assignment.float()
        entropy_by_cell = -(
            assignment_float * torch.log(assignment_float.clamp_min(1e-8))
        ).sum(dim=2)
        entropy_by_patient = (entropy_by_cell * cell_mask).sum(dim=1) / cell_mask.sum(dim=1).clamp_min(1)
        return diversity, entropy_by_patient.mean()

    def regularization(
        self,
        assignment: torch.Tensor,
        diversity_weight: float,
        sparsity_weight: float,
        cell_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        diversity, entropy = self.regularization_terms(assignment, cell_mask)
        return diversity_weight * diversity + sparsity_weight * entropy


class PrototypeAbundanceMIL(PrototypeBase):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_prototypes: int,
        prototype_tau: float,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__(input_dim, num_prototypes, prototype_tau)
        self.classifier = nn.Sequential(
            nn.Linear(num_prototypes, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes)
        )

    def forward(
        self,
        z: torch.Tensor,
        cell_mask: torch.Tensor | None = None,
        features_normalized: bool = False,
    ) -> Dict[str, torch.Tensor]:
        abundance, assignment, similarity = self.prototype_summary(z, cell_mask, features_normalized)
        classifier_input = abundance.unsqueeze(0) if abundance.ndim == 1 else abundance
        logits = self.classifier(classifier_input)
        return {
            "logits": logits,
            "probs": F.softmax(logits, dim=1),
            "pred": torch.argmax(logits, dim=1),
            "abundance": abundance,
            "assignment": assignment,
            "similarity": similarity,
        }


class PrototypeLinearContributionMIL(PrototypeBase):
    """Prototype-abundance MIL with an additive, class-specific linear head."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_prototypes: int,
        prototype_tau: float,
        hidden_dim: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(input_dim, num_prototypes, prototype_tau)
        self.classifier = nn.Linear(num_prototypes, num_classes)

    def forward(
        self,
        z: torch.Tensor,
        cell_mask: torch.Tensor | None = None,
        features_normalized: bool = False,
    ) -> Dict[str, torch.Tensor]:
        abundance, assignment, similarity = self.prototype_summary(z, cell_mask, features_normalized)
        abundance_batch = abundance.unsqueeze(0) if abundance.ndim == 1 else abundance
        logits = self.classifier(abundance_batch)
        # [batch, prototype, class]; sums over prototypes reproduce logits minus bias.
        contributions = (
            abundance_batch.unsqueeze(2) * self.classifier.weight.t().unsqueeze(0)
        )
        return {
            "logits": logits,
            "probs": F.softmax(logits, dim=1),
            "pred": torch.argmax(logits, dim=1),
            "abundance": abundance,
            "assignment": assignment,
            "similarity": similarity,
            "prototype_contributions": contributions,
            "class_bias": self.classifier.bias,
        }


def sample_feature_bag(features: torch.Tensor, bag_size: int, rng: random.Random, device: torch.device) -> torch.Tensor:
    n = int(features.shape[0])
    if n < 1:
        raise ValueError("A patient feature bag cannot be empty.")
    # ``bag_size <= 0`` explicitly selects all cached cells, without
    # fixed-size subsampling or replacement padding.
    if bag_size <= 0:
        return features.to(device=device, dtype=torch.float32, non_blocking=True)
    indices = rng.sample(range(n), bag_size) if n >= bag_size else [rng.randrange(n) for _ in range(bag_size)]
    return features[indices].to(device=device, dtype=torch.float32, non_blocking=True)


def initialize_prototypes(
    model: PrototypeBase,
    cache: Dict[str, object],
    records: Sequence[object],
    init_mode: str,
    seed: int,
    max_samples: int = 20000,
) -> None:
    """Preserved random/K-means initialization used in the complete project."""
    if init_mode == "random":
        return
    if init_mode != "kmeans":
        raise ValueError(f"Unknown prototype initialization: {init_mode}")
    rng = random.Random(seed)
    samples: list[torch.Tensor] = []
    patients = cache["patients"]
    for record in records:
        features = patients[record.patient_id]["features"]
        take = min(int(features.shape[0]), max(1, max_samples // max(len(records), 1)))
        indices = rng.sample(range(int(features.shape[0])), take) if int(features.shape[0]) > take else list(range(int(features.shape[0])))
        samples.append(features[indices].to(dtype=torch.float32))
    matrix = torch.cat(samples, dim=0)
    if len(matrix) > max_samples:
        matrix = matrix[rng.sample(range(len(matrix)), max_samples)]
    centers = MiniBatchKMeans(
        n_clusters=model.num_prototypes,
        random_state=seed,
        batch_size=2048,
        n_init=3,
    ).fit(matrix.numpy()).cluster_centers_
    with torch.no_grad():
        model.prototypes.copy_(torch.from_numpy(centers).to(model.prototypes))
