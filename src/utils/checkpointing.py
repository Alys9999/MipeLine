"""Checkpoint + rclone utilities."""
from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

logger = logging.getLogger(__name__)


@dataclass
class RcloneResult:
    returncode: int
    stdout: str
    stderr: str


class RcloneLike(Protocol):
    def copy(self, src: str, dst: str) -> RcloneResult: ...

    def lsf(self, path: str) -> RcloneResult: ...

    def delete(self, target: str) -> RcloneResult: ...


class Rclone:
    def __init__(self, binary: str = "rclone") -> None:
        self.binary = binary

    def _run(self, *args: str) -> RcloneResult:
        import subprocess  # local import to keep tests fast

        cmd = (self.binary, *args)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return RcloneResult(proc.returncode, proc.stdout.strip(), proc.stderr.strip())

    def copy(self, src: str, dst: str) -> RcloneResult:
        return self._run("copy", src, dst)

    def lsf(self, path: str) -> RcloneResult:
        return self._run("lsf", path)

    def delete(self, target: str) -> RcloneResult:
        return self._run("delete", target)


class CheckpointError(RuntimeError):
    pass


class CheckpointManager:
    def __init__(
        self,
        local_dir: str,
        remote_path: str,
        require_remote: bool,
        max_retries: int,
        backoff_s: int,
        preflight: dict,
        rclone: RcloneLike | None = None,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.remote_path = remote_path.rstrip("/")
        self.require_remote = require_remote
        self.max_retries = max(1, max_retries)
        self.backoff_s = max(1, backoff_s)
        self.preflight_cfg = preflight
        self.rclone = rclone or Rclone()
        self.local_dir.mkdir(parents=True, exist_ok=True)

    # Preflight logic
    def preflight_verify(self) -> None:
        if not self.preflight_cfg.get("enable", True):
            logger.info("Checkpoint preflight disabled")
            return

        tmp_name = f"{self.preflight_cfg.get('filename_prefix', '.preflight')}-{uuid.uuid4().hex}"
        tmp_path = self.local_dir / tmp_name
        tmp_path.write_text("preflight", encoding="utf-8")
        remote_file = f"{self.remote_path}/{tmp_name}"

        copy_result = self.rclone.copy(str(tmp_path), remote_file)
        if copy_result.returncode != 0:
            raise CheckpointError(
                f"Preflight rclone copy failed: {copy_result.stderr or copy_result.stdout}"
            )

        lsf_result = self.rclone.lsf(remote_file)
        if lsf_result.returncode != 0 or tmp_name not in lsf_result.stdout:
            raise CheckpointError("Preflight verification failed: file missing remotely")

        delete_result = self.rclone.delete(remote_file)
        if delete_result.returncode != 0:
            logger.warning("Preflight cleanup failed: %s", delete_result.stderr)
        tmp_path.unlink(missing_ok=True)
        logger.info("Checkpoint remote preflight succeeded")

    def save(self, model_state: dict, step: int) -> Path:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        ckpt_name = f"step={step}.ckpt"
        ckpt_path = self.local_dir / ckpt_name
        torch.save(model_state, ckpt_path)
        logger.info("Saved checkpoint locally to %s", ckpt_path)

        upload_success = self._upload_with_retries(ckpt_path)
        if not upload_success and self.require_remote:
            raise CheckpointError("Remote checkpoint upload failed; aborting per policy")

        if upload_success:
            ok_path = ckpt_path.with_suffix(ckpt_path.suffix + ".ok")
            ok_path.write_text("remote upload ok", encoding="utf-8")
            logger.info("Wrote OK marker %s", ok_path)
        return ckpt_path

    def _upload_with_retries(self, path: Path) -> bool:
        attempts = 0
        remote_target = f"{self.remote_path}/{path.name}"
        while attempts < self.max_retries:
            attempts += 1
            result = self.rclone.copy(str(path), remote_target)
            if result.returncode == 0:
                logger.info("Uploaded checkpoint on attempt %s", attempts)
                return True
            logger.error(
                "Checkpoint upload failed (attempt %s/%s): %s | %s",
                attempts,
                self.max_retries,
                result.stdout,
                result.stderr,
            )
            if attempts < self.max_retries:
                sleep_time = self.backoff_s * (2 ** (attempts - 1))
                logger.info("Retrying upload after %ss", sleep_time)
                time.sleep(sleep_time)
        return False

    def enforce_remote_before_training(self) -> None:
        if self.require_remote and not self.remote_path:
            raise CheckpointError("Remote path must be set when require_remote=true")
