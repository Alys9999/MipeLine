from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, RichProgressBar
from pytorch_lightning.loggers import WandbLogger

import src.data.modules  # noqa: F401 - ensures registry side-effects
import src.models.simple_model  # noqa: F401
from src.utils.checkpointing import CheckpointError, CheckpointManager
from src.utils.logging import configure_logging
from src.utils.registry import DATA_REGISTRY, MODEL_REGISTRY
from src.utils.seed import set_global_seed

logger = logging.getLogger(__name__)


class RemoteCheckpointCallback(Callback):
    def __init__(self, manager: CheckpointManager, every_n_steps: int, wandb_logger: WandbLogger | None = None) -> None:
        super().__init__()
        self.manager = manager
        self.every_n_steps = max(1, every_n_steps)
        self.wandb_logger = wandb_logger
        self._last_path: Path | None = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        should_checkpoint = (
            trainer.global_step > 0 and trainer.global_step % self.every_n_steps == 0
        )
        if should_checkpoint:
            self._save(trainer, pl_module)

    def on_train_end(self, trainer, pl_module) -> None:
        self._save(trainer, pl_module)
        if self._last_path and self.wandb_logger:
            self._log_artifact(self._last_path)

    def _save(self, trainer, pl_module) -> None:
        state = {"state_dict": pl_module.state_dict(), "global_step": trainer.global_step}
        self._last_path = self.manager.save(state, trainer.global_step)

    def _log_artifact(self, ckpt_path: Path) -> None:
        try:
            import wandb
        except ImportError:  # pragma: no cover - optional
            logger.warning("wandb not installed; skipping artifact upload")
            return
        artifact = wandb.Artifact(name=f"checkpoint-{ckpt_path.stem}", type="model")
        artifact.add_file(str(ckpt_path))
        ok_marker = ckpt_path.with_suffix(ckpt_path.suffix + ".ok")
        if ok_marker.exists():
            artifact.add_file(str(ok_marker))
        self.wandb_logger.experiment.log_artifact(artifact)


def _init_wandb(cfg: DictConfig) -> WandbLogger | None:
    if not cfg.wandb.enable:
        return None
    os.environ["WANDB_MODE"] = cfg.wandb.mode
    logger.info("Initializing W&B in %s mode", cfg.wandb.mode)
    wandb_logger = WandbLogger(
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        group=cfg.wandb.group,
        tags=cfg.wandb.tags,
        name=cfg.wandb.run_name,
    )
    wandb_logger.experiment.config.update(OmegaConf.to_container(cfg, resolve=True))
    wandb_logger.experiment.log_code(root=str(Path.cwd()))
    return wandb_logger


def _instantiate_from_registry(registry, key: str, params: Dict[str, Any]):
    return registry.get(key)(**params)


@hydra.main(config_path="../configs", config_name="exp", version_base=None)
def main(cfg: DictConfig) -> None:
    configure_logging(cfg.logging.level, cfg.logging.rich)
    set_global_seed(cfg.env.seed, cfg.env.deterministic, cfg.env.allow_tf32)

    data_params = OmegaConf.to_container(cfg.data.params, resolve=True) or {}
    model_params = OmegaConf.to_container(cfg.model.params, resolve=True) or {}
    datamodule = _instantiate_from_registry(DATA_REGISTRY, cfg.data.module, data_params)
    model = _instantiate_from_registry(MODEL_REGISTRY, cfg.model.module, model_params)

    manager = CheckpointManager(
        local_dir=to_absolute_path(cfg.checkpoint.local_dir),
        remote_path=cfg.checkpoint.remote_path,
        require_remote=cfg.checkpoint.require_remote,
        max_retries=cfg.checkpoint.max_retries,
        backoff_s=cfg.checkpoint.backoff_s,
        preflight=OmegaConf.to_container(cfg.checkpoint.preflight, resolve=True),
    )
    manager.enforce_remote_before_training()
    manager.preflight_verify()

    wandb_logger = _init_wandb(cfg)

    callbacks = [
        RemoteCheckpointCallback(manager, cfg.checkpoint.every_n_steps, wandb_logger),
        LearningRateMonitor(logging_interval="step"),
        RichProgressBar(),
    ]

    trainer = Trainer(
        accelerator=cfg.train.accelerator,
        devices=cfg.train.devices,
        strategy=cfg.train.strategy,
        precision=cfg.train.precision,
        gradient_clip_val=cfg.train.grad_clip,
        max_epochs=cfg.train.max_epochs,
        limit_train_batches=cfg.train.limit_train_batches,
        limit_val_batches=cfg.train.limit_val_batches,
        accumulate_grad_batches=cfg.train.accumulate_grad_batches,
        log_every_n_steps=cfg.train.log_every_n_steps,
        val_check_interval=cfg.train.val_check_interval,
        enable_progress_bar=cfg.train.enable_progress_bar,
        enable_checkpointing=False,
        logger=wandb_logger,
        callbacks=callbacks,
        default_root_dir=to_absolute_path(cfg.checkpoint.local_dir),
        detect_anomaly=cfg.train.detect_anomaly,
    )

    trainer.fit(model, datamodule=datamodule)


if __name__ == "__main__":
    try:
        main()
    except CheckpointError as err:
        logger.error("Checkpointing failure: %s", err)
        raise
