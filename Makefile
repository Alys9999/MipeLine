SHELL := /usr/bin/env bash

.PHONY: setup lint test train submit sweep

setup:
	@micromamba env create -f envs/environment.yml -y || echo "Environment already exists"

lint:
	ruff check src tests
	ruff format --check src tests

test:
	pytest -q

train:
	python -m src.train

submit:
	python -m src.train hydra/launcher=submitit_slurm

sweep:
	python -m src.train --multirun sweeps.enable=true
