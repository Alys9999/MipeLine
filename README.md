# ML Pipeline Scaffold (Hydra + Lightning + rclone)

A production-ready scaffold that keeps **configs/exp.yaml** as the single source of truth for
training, environment, Slurm/Submitit, checkpoints, and W&B tracking.

## Repo Layout

```
configs/              # Hydra config with Submitit launcher wiring
envs/environment.yml  # micromamba/conda spec
src/                  # Lightning training entrypoint + registries/utilities
scripts/              # Thin wrappers for local + Slurm runs
tests/                # Unit + pipeline smoke tests + standalone runner
```

## Quickstart

1. **Create the environment** (Micromamba or Conda):
   ```bash
   micromamba env create -f envs/environment.yml -y
   micromamba activate ml-pipeline
   ```
2. **Run tests (CPU friendly, offline)**:
   ```bash
   make test            # runs pytest -q
   python tests/run_all_tests.py  # alternate single-file runner
   ```
3. **Train locally** (edits only happen in `configs/exp.yaml`):
   ```bash
   make train           # python -m src.train
   ```
   > Tip: set `train.accelerator: cpu` + `ddp.devices: 1` for CPU-only development machines.
4. **Submit to Slurm via Submitit** (same config):
   ```bash
   make submit          # python -m src.train hydra/launcher=submitit_slurm
   ```

## Single-file control (`configs/exp.yaml`)

All knobs—environment seeds, dataset params, model hparams, optimizer/precision, DDP/Slurm
resources, checkpoints, W&B, optional preprocess clusters, optional sweeps—live in this single
Hydra config. Change `checkpoint.remote_path`, `wandb.mode`, `ddp.devices`, etc. without touching
code.

Key sections:
- `env`: seeds/determinism/TF32 controls
- `data` & `model`: registry keys + kwargs so you only focus on content
- `train`: Lightning `Trainer` knobs, grad clipping, precision, logging cadence
- `checkpoint`: local dir, remote target, retry/backoff, `.preflight` checks, `require_remote`
- `ddp` & `slurm`: node/device counts + Submitit mapping (see `configs/hydra/launcher/...`)
- `wandb`: enable/offline toggles, entity/project metadata
- `preprocess` & `sweeps`: opt-in Dask Jobqueue + Hydra sweeps hooks

## Mandatory rclone checkpoints

Before training, `CheckpointManager.preflight_verify()` uploads a short-lived marker file via
rclone → runs `lsf` to confirm → deletes remotely. Any failure raises `CheckpointError` and stops the
run.

During training, `RemoteCheckpointCallback` saves local checkpoints, runs `_upload_with_retries()`
with exponential backoff, and writes `.ckpt.ok` sidecars only after a successful remote upload. If
`checkpoint.require_remote=true`, the run hard-fails after the last retry.

## W&B integration

- Toggle in config (`wandb.enable` / `wandb.mode`)
- Logs the resolved Hydra config, code snapshot, metrics, and remote-ready checkpoint artifacts
- Offline mode works by setting `wandb.mode: offline` (no network requirement)

## Slurm / Submitit workflow

No custom `sbatch`: `configs/hydra/launcher/submitit_slurm.yaml` maps config values (`slurm.*`,
`ddp.devices`, etc.) to Submitit fields. Run on the cluster with the same Python entrypoint:

```bash
python -m src.train hydra/launcher=submitit_slurm exp=exp
```

Submitit handles job directories and logs under `hydra.sweep.dir/.submitit/<run-name>`; Slurm logs
respect `${exp.run_name}` automatically.

## Optional Dask + DVC hooks

- Set `preprocess.enable=true` to gate creating a `dask_jobqueue.SLURMCluster` via
  `src/utils/slurm.build_optional_slurm_cluster` (extend as needed for ETL workloads).
- `dvc` is included in the environment spec so you can add dataset/model versioning when desired.

## Scripts & Automation

- `scripts/run_local.sh` / `scripts/run_slurm.sh` wrap the canonical commands
- `Makefile` short-hands: `make setup|lint|test|train|submit|sweep`
- `.gitignore` keeps checkpoints/logs/local envs out of version control

## rclone remote preflight checklist

1. Configure your remote (e.g., `rclone config` → `myremote:`)
2. Update `checkpoint.remote_path` in `configs/exp.yaml`
3. Run `python -m src.train +checkpoint.preflight.enable=true`
4. The training job halts immediately if upload/list/delete fails; fix credentials or connectivity
   before re-running.

## W&B online/offline tips

- Online: export `WANDB_API_KEY` before training, keep `wandb.mode: online`
- Offline: set `wandb.mode: offline` (uploads cached locally until `wandb sync`)
- Disable entirely with `wandb.enable: false` (no dependency at runtime)

## Next steps

1. Drop in your real `LightningDataModule` + model implementation and register them via the
   decorators in `src/data/modules.py` and `src/models/simple_model.py`
2. Extend the tests with dataset/model-specific assertions—`tests/test_pipeline.py` already wires up
   a one-step smoke test with an `AlwaysOkRclone` double, so it is safe for CI
3. Plug this scaffold into CI/CD (GitHub Actions, GitLab, etc.) by reusing `make lint` / `make test`

Happy experimenting!
