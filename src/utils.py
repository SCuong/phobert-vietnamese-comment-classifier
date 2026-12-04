"""
Utility functions for logging, reproducibility, environment inspection, and artifact serialization.
"""

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seed across all libraries for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logger(name: str = "vn_social") -> logging.Logger:
    """Set up standard logger formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def save_json(data: Dict[str, Any], path: Path, indent: int = 2) -> None:
    """Safely serialize dictionary to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file into dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def inspect_system_environment() -> Dict[str, Any]:
    """Inspect and return hardware, Python, PyTorch, and CUDA runtime specs."""
    import platform

    env_info: Dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
    }

    try:
        import psutil

        ram_bytes = psutil.virtual_memory().total
        env_info["ram_gb"] = round(ram_bytes / (1024**3), 2)
        env_info["cpu_count_logical"] = psutil.cpu_count(logical=True)
        env_info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    except ImportError:
        pass

    try:
        import torch

        env_info["torch_version"] = torch.__version__
        env_info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env_info["cuda_version"] = torch.version.cuda
            env_info["gpu_count"] = torch.cuda.device_count()
            env_info["gpu_name"] = torch.cuda.get_device_name(0)
            env_info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
        else:
            env_info["cuda_version"] = None
            env_info["gpu_device"] = "CPU (No CUDA available in current PyTorch build)"
    except ImportError:
        env_info["torch_version"] = "Not installed"

    return env_info
