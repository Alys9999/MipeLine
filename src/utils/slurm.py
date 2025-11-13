"""Helpers for interacting with Slurm environments."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping


def is_running_on_slurm() -> bool:
    return "SLURM_JOB_ID" in os.environ


def get_slurm_job_id() -> str | None:  # pragma: no cover - env accessor
    return os.environ.get("SLURM_JOB_ID")


def get_slurm_log_dir(base: str = "logs") -> Path:
    job_id = get_slurm_job_id() or "local"
    path = Path(base) / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_optional_slurm_cluster(config: Mapping[str, Any]):
    """Build a Dask SLURMCluster if dask-jobqueue is installed."""
    try:
        from dask_jobqueue import SLURMCluster
    except ImportError as err:  # pragma: no cover - optional dependency
        raise RuntimeError("dask-jobqueue must be installed for preprocess cluster support") from err

    cluster = SLURMCluster(**config)
    cluster.scale(jobs=config.get("jobs", 1))
    return cluster
