#!/usr/bin/env bash
set -euo pipefail

python -m src.train hydra/launcher=submitit_slurm
