"""Global seeding for reproducible runs."""

import os
import random

import numpy as np


def set_all_seeds(seed: int) -> None:
    """Seed every RNG the pipeline touches.

    Seeds ``random``, ``numpy``, ``torch`` (CPU and CUDA) and sets cuDNN to
    deterministic mode. Called at the top of every CLI entry point so a run
    is fully determined by its config + seed.

    Args:
        seed: The seed value recorded in the run's config.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # torch import is deferred so light-weight commands (prepare/report) and
    # their tests do not pay the multi-second torch import cost.
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
