from pathlib import Path

import pytest

from src.utils.checkpointing import CheckpointError, CheckpointManager, RcloneResult


class FakeRclone:
    def __init__(self, copy=None, lsf=None, delete=None):
        self.copy_results = list(copy or [])
        self.lsf_results = list(lsf or [])
        self.delete_results = list(delete or [])

    @staticmethod
    def _default_result():
        return RcloneResult(0, "", "")

    def _next(self, store):
        return store.pop(0) if store else self._default_result()

    def copy(self, src, dst):
        return self._next(self.copy_results)

    def lsf(self, path):
        return self._next(self.lsf_results)

    def delete(self, target):
        return self._next(self.delete_results)


def build_manager(tmp_path, **kwargs):
    cfg = dict(
        local_dir=tmp_path,
        remote_path="remote:path",
        require_remote=True,
        max_retries=3,
        backoff_s=0,
        preflight={"enable": True, "filename_prefix": ".preflight"},
        rclone=kwargs.pop("rclone", None),
    )
    cfg.update(kwargs)
    return CheckpointManager(**cfg)


def test_preflight_success(tmp_path):
    rclone = FakeRclone(
        copy=[RcloneResult(0, "", "")],
        lsf=[RcloneResult(0, "something", "")],
        delete=[RcloneResult(0, "", "")],
    )
    mgr = build_manager(tmp_path, rclone=rclone)
    mgr.preflight_verify()


def test_preflight_copy_failure(tmp_path):
    rclone = FakeRclone(copy=[RcloneResult(1, "", "copy failed")])
    mgr = build_manager(tmp_path, rclone=rclone)
    with pytest.raises(CheckpointError) as err:
        mgr.preflight_verify()
    assert "copy failed" in str(err.value)


def test_preflight_lsf_missing(tmp_path):
    rclone = FakeRclone(
        copy=[RcloneResult(0, "", "")],
        lsf=[RcloneResult(0, "", "")],
    )
    mgr = build_manager(tmp_path, rclone=rclone)
    with pytest.raises(CheckpointError):
        mgr.preflight_verify()


def test_upload_with_retries(tmp_path):
    rclone = FakeRclone(
        copy=[RcloneResult(1, "", "fail"), RcloneResult(0, "ok", "")],
    )
    mgr = build_manager(tmp_path, rclone=rclone, preflight={"enable": False})
    ckpt = tmp_path / "ckpt.ckpt"
    ckpt.write_text("data", encoding="utf-8")
    assert mgr._upload_with_retries(ckpt)


def test_save_requires_remote(tmp_path):
    rclone = FakeRclone(copy=[RcloneResult(1, "", "fail")] * 3)
    mgr = build_manager(tmp_path, rclone=rclone, preflight={"enable": False})
    with pytest.raises(CheckpointError):
        mgr.save({"state": 1}, step=1)


def test_save_writes_ok(tmp_path):
    rclone = FakeRclone(copy=[RcloneResult(0, "", "")])
    mgr = build_manager(tmp_path, rclone=rclone, preflight={"enable": False})
    path = mgr.save({"state": 1}, step=5)
    ok_path = Path(f"{path}.ok")
    assert ok_path.exists()
