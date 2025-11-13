from pathlib import Path

from omegaconf import OmegaConf

import src.data.modules  # noqa: F401
import src.models.simple_model  # noqa: F401
from src.utils.checkpointing import CheckpointManager, RcloneResult
from src.utils.registry import DATA_REGISTRY, MODEL_REGISTRY


class AlwaysOkRclone:
    def copy(self, src, dst):
        return RcloneResult(0, "", "")

    def lsf(self, path):
        filename = path.split("/")[-1]
        return RcloneResult(0, filename, "")

    def delete(self, target):
        return RcloneResult(0, "", "")


def test_pipeline_smoke(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    cfg = OmegaConf.load(project_root / "configs/exp.yaml")
    data_cfg = OmegaConf.to_container(cfg.data.params, resolve=True)
    model_cfg = OmegaConf.to_container(cfg.model.params, resolve=True)

    datamodule = DATA_REGISTRY.get(cfg.data.module)(**data_cfg)
    datamodule.setup()
    batch = next(iter(datamodule.train_dataloader()))

    model = MODEL_REGISTRY.get(cfg.model.module)(**model_cfg)
    logits = model(batch[0])
    assert logits.shape[0] == batch[0].shape[0]

    rclone = AlwaysOkRclone()
    manager = CheckpointManager(
        local_dir=tmp_path,
        remote_path="remote:bucket",
        require_remote=True,
        max_retries=1,
        backoff_s=0,
        preflight=OmegaConf.to_container(cfg.checkpoint.preflight, resolve=True),
        rclone=rclone,
    )

    manager.preflight_verify()
    ckpt_path = manager.save({"state_dict": model.state_dict()}, step=100)
    assert Path(f"{ckpt_path}.ok").exists()
