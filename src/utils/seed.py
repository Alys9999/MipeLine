"""Reproducibility utilities."""
from __future__ import annotations

import os
import random

import numpy as np
import torch
from pytorch_lightning.utilities.seed import seed_everything


def set_global_seed(seed: int, deterministic: bool = True, allow_tf32: bool = False) -> None:
    seed_everything(seed, workers=True)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
