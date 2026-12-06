from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_trusted_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> Any:
    """Load local project checkpoints across PyTorch's weights_only default change."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)
