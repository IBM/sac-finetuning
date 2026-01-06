import os
import random

import numpy as np
import torch
from loguru import logger


def seed_everything(seed: int):
    """Seed everything to make the run reproducible"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


class StreamToLogger:
    """Taken from https://loguru.readthedocs.io/en/stable/resources/recipes.html#capturing-standard-stdout-stderr-and-warnings"""

    def __init__(self, level: str = "INFO"):
        """Constructor

        Args:
            level: Level of logging to capture. Defaults to "INFO".
        """
        self._level = level

    def write(self, buffer: str) -> None:
        """Writes std stream to logger.

        Args:
            buffer: Incoming stream.
        """
        for line in buffer.rstrip().splitlines():
            logger.opt(depth=1).log(self._level, line.rstrip())

    def flush(self) -> None:
        """Flush stream."""
        pass
