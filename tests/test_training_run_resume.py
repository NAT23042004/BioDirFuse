import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from scripts.training.run import (
    _checkpoint_epoch,
    _configure_device,
    _data_fingerprint_key,
    _restored_run_state,
    _source_fingerprint,
    _validate_resume_epoch_budget,
    _validate_resume_provenance,
    _validate_resume_runtime_limits,
)


def test_checkpoint_epoch_prefers_run_state_epoch():
    checkpoint = {"run_state": {"epoch": 7}, "tag": "epoch3"}

    assert _checkpoint_epoch(checkpoint) == 7


def test_checkpoint_epoch_falls_back_to_tag_or_path():
    assert _checkpoint_epoch({"tag": "epoch12"}) == 12
    assert _checkpoint_epoch({"tag": "unknown"}, "/tmp/latest_epoch9.pt") == 9
    assert _checkpoint_epoch({"tag": "unknown"}) == 0


def test_restored_run_state_preserves_validation_best_and_epoch_records():
    checkpoint = {
        "run_state": {
            "epoch": 4,
            "best_val_mrr": 0.3,
            "best_result_str": "best",
            "best_valid": {"mrr": 0.3},
            "best_test": {"mrr": 0.2},
            "best_epoch": 3,
            "best_checkpoint_path": "/tmp/best.pt",
            "epochs": [{"epoch": 3}],
            "runtime_limits": {"max_train_batches": 1},
        }
    }

    state = _restored_run_state(checkpoint, "/tmp/latest_epoch4.pt")

    assert state["completed_epoch"] == 4
    assert state["best_epoch"] == 3
    assert state["best_val_mrr"] == 0.3
    assert state["best_checkpoint_path"] == "/tmp/best.pt"
    assert state["epochs"] == [{"epoch": 3}]
    assert state["runtime_limits"] == {"max_train_batches": 1}


def test_validate_resume_runtime_limits_rejects_bounded_full_mismatch():
    checkpoint = {
        "run_state": {
            "runtime_limits": {
                "max_train_batches": 1,
                "train_batch_sampling": "random",
                "max_eval_queries": 2,
                "eval_query_sampling": "random",
            }
        }
    }
    current_limits = {
        "max_train_batches": None,
        "train_batch_sampling": "full",
        "max_eval_queries": None,
        "eval_query_sampling": "full",
    }

    with pytest.raises(ValueError, match="Checkpoint runtime limits are incompatible"):
        _validate_resume_runtime_limits(checkpoint, current_limits, "/tmp/latest_epoch1.pt")


def test_validate_resume_epoch_budget_rejects_checkpoint_beyond_requested_epochs():
    with pytest.raises(ValueError, match="exceeds requested num_epochs=1"):
        _validate_resume_epoch_budget(completed_epoch=2, num_epochs=1)

    _validate_resume_epoch_budget(completed_epoch=2, num_epochs=2)
    _validate_resume_epoch_budget(completed_epoch=2, num_epochs=3)


def test_validate_resume_provenance_rejects_source_or_data_mismatch():
    source_state = {
        "git_commit": "commit-a",
        "git_diff_sha256": "diff-a",
        "git_untracked_sha256": "untracked-a",
    }
    data_fingerprints = {
        "files": {
            "train": {
                "exists": True,
                "sha256": "a" * 64,
                "size_bytes": 10,
                "rows": 1,
            }
        }
    }
    checkpoint = {
        "run_state": {
            "source_state": source_state,
            "data_fingerprints": data_fingerprints,
        }
    }

    _validate_resume_provenance(checkpoint, source_state, data_fingerprints, "/tmp/latest_epoch1.pt")

    mismatched_source = {**source_state, "git_diff_sha256": "diff-b"}
    with pytest.raises(ValueError, match="source provenance is incompatible"):
        _validate_resume_provenance(checkpoint, mismatched_source, data_fingerprints, "/tmp/latest_epoch1.pt")

    mismatched_data = {
        "files": {
            "train": {
                "exists": True,
                "sha256": "b" * 64,
                "size_bytes": 10,
                "rows": 1,
            }
        }
    }
    with pytest.raises(ValueError, match="data fingerprints are incompatible"):
        _validate_resume_provenance(checkpoint, source_state, mismatched_data, "/tmp/latest_epoch1.pt")


def test_configure_device_requires_cuda_when_requested(monkeypatch):
    from biodirfuse.config.parser import load_config

    config = load_config("configs/mock/template.yaml")
    config.trainer.device = "cuda"
    config.trainer.use_amp = True
    monkeypatch.setattr("scripts.training.run.torch.cuda.is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA was required"):
        _configure_device(config, require_cuda=True)

    _configure_device(config, require_cuda=False)
    assert config.trainer.device == "cpu"
    assert config.trainer.use_amp is False


def test_restored_run_state_uses_best_checkpoint_path_when_resuming_from_best_file():
    checkpoint = {
        "kind": "best",
        "run_state": {
            "epoch": 4,
            "best_epoch": 4,
            "best_val_mrr": 0.3,
        },
    }

    state = _restored_run_state(checkpoint, "/tmp/best_epoch4.pt")

    assert state["best_checkpoint_path"] == "/tmp/best_epoch4.pt"


def test_restored_run_state_prefers_resumed_best_file_over_stale_embedded_best_path():
    checkpoint = {
        "kind": "best",
        "run_state": {
            "epoch": 8,
            "best_epoch": 8,
            "best_val_mrr": 0.4,
            "best_checkpoint_path": "/tmp/deleted_previous_best.pt",
        },
    }

    state = _restored_run_state(checkpoint, "/tmp/best_epoch8.pt")

    assert state["best_checkpoint_path"] == "/tmp/best_epoch8.pt"


def test_missing_resume_checkpoint_raises_file_not_found(tmp_path):
    from biodirfuse.config.parser import load_config
    from biodirfuse.training.trainer import Trainer

    config = load_config("configs/mock/template.yaml")
    config.trainer.save_dir = str(tmp_path / "results")
    trainer = Trainer(config.data_loader, config.model, config.trainer)

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        trainer.load_checkpoint(str(tmp_path / "missing.pt"))


def test_checkpoint_save_preserves_existing_file_when_atomic_write_fails(tmp_path, monkeypatch):
    from biodirfuse.config.parser import load_config
    from biodirfuse.training.trainer import Trainer

    config = load_config("configs/mock/template.yaml")
    config.trainer.save_dir = str(tmp_path / "results")
    trainer = Trainer(config.data_loader, config.model, config.trainer)

    checkpoint_path = trainer.save_checkpoint(tag="epoch1", kind="latest", extra_state={"epoch": 1})

    def failing_save(_payload, path, *_args, **_kwargs):
        Path(path).write_bytes(b"partial checkpoint")
        raise RuntimeError("simulated checkpoint write failure")

    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(RuntimeError, match="simulated checkpoint write failure"):
        trainer.save_checkpoint(tag="epoch1", kind="latest", extra_state={"epoch": 2})

    preserved_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert preserved_checkpoint["run_state"]["epoch"] == 1
    assert trainer.latest_checkpoint_path == checkpoint_path
    assert not list(Path(trainer.save_dir).glob(".latest_epoch1.pt.*.tmp"))


def test_training_cli_resumes_from_latest_checkpoint_and_preserves_epoch_history(tmp_path):
    save_dir = tmp_path / "resume_run"
    continuous_save_dir = tmp_path / "continuous_run"

    def command_for(path: Path) -> list[str]:
        return [
            sys.executable,
            "-m",
            "scripts.training.run",
            "--config",
            "configs/mock/template.yaml",
            "--save-dir",
            str(path),
            "--seed",
            "1234",
            "--eval-interval",
            "1",
            "--max-train-batches",
            "1",
            "--max-eval-queries",
            "2",
            "--num-threads",
            "1",
            "--log-level",
            "ERROR",
        ]

    base_command = command_for(save_dir)

    subprocess.run([*base_command, "--num-epochs", "1"], check=True)
    latest_checkpoint = next(save_dir.rglob("latest_epoch1.pt"))
    best_checkpoint = next(save_dir.rglob("best_epoch*.pt"))
    best_payload = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    assert best_payload["run_state"]["best_checkpoint_path"] == str(best_checkpoint)
    assert best_payload["run_state"]["runtime_limits"] == {
        "max_train_batches": 1,
        "train_batch_sampling": "random",
        "max_eval_queries": 2,
        "eval_query_sampling": "random",
    }
    assert _source_fingerprint(best_payload["run_state"]["source_state"]) != (None, None, None)
    assert _data_fingerprint_key(best_payload["run_state"]["data_fingerprints"])
    assert "data_loader_state" in best_payload
    assert "rng_state" in best_payload

    subprocess.run(
        [
            *base_command,
            "--num-epochs",
            "2",
            "--resume-from",
            str(latest_checkpoint),
        ],
        check=True,
    )

    resumed_summaries = []
    for summary_path in save_dir.rglob("run_summary.json"):
        summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        if summary["resumed_from_checkpoint"] == str(latest_checkpoint):
            resumed_summaries.append(summary)

    assert len(resumed_summaries) == 1
    resumed_summary = resumed_summaries[0]
    assert [record["epoch"] for record in resumed_summary["epochs"]] == [1, 2]
    assert resumed_summary["latest_checkpoint_path"].endswith("latest_epoch2.pt")
    assert resumed_summary["bounded_run"] is True

    subprocess.run([*command_for(continuous_save_dir), "--num-epochs", "2"], check=True)
    continuous_summary_path = next(continuous_save_dir.rglob("run_summary.json"))
    continuous_summary = json.loads(continuous_summary_path.read_text(encoding="utf-8"))

    for resumed_record, continuous_record in zip(
        resumed_summary["epochs"],
        continuous_summary["epochs"],
        strict=True,
    ):
        assert resumed_record["epoch"] == continuous_record["epoch"]
        assert resumed_record["loss_sum"] == pytest.approx(continuous_record["loss_sum"])
        assert resumed_record["average_loss"] == pytest.approx(continuous_record["average_loss"])
        assert resumed_record["valid"] == pytest.approx(continuous_record["valid"])
        assert resumed_record["test"] == pytest.approx(continuous_record["test"])


def test_training_cli_regenerates_summary_when_resuming_completed_checkpoint(tmp_path):
    save_dir = tmp_path / "resume_complete_run"
    command = [
        sys.executable,
        "-m",
        "scripts.training.run",
        "--config",
        "configs/mock/template.yaml",
        "--save-dir",
        str(save_dir),
        "--seed",
        "1234",
        "--eval-interval",
        "1",
        "--max-train-batches",
        "1",
        "--max-eval-queries",
        "2",
        "--num-threads",
        "1",
        "--log-level",
        "ERROR",
    ]

    subprocess.run([*command, "--num-epochs", "1"], check=True)
    latest_checkpoint = next(save_dir.rglob("latest_epoch1.pt"))
    best_checkpoint = next(save_dir.rglob("best_epoch*.pt"))
    summary_path = next(save_dir.rglob("run_summary.json"))
    summary_path.unlink()

    subprocess.run(
        [
            *command,
            "--num-epochs",
            "1",
            "--resume-from",
            str(latest_checkpoint),
        ],
        check=True,
    )

    summaries = []
    for path in save_dir.rglob("run_summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["resumed_from_checkpoint"] == str(latest_checkpoint):
            summaries.append(summary)

    assert len(summaries) == 1
    regenerated_summary = summaries[0]
    assert [record["epoch"] for record in regenerated_summary["epochs"]] == [1]
    assert regenerated_summary["latest_checkpoint_path"] == str(latest_checkpoint)
    assert regenerated_summary["best_checkpoint_path"] == str(best_checkpoint)
    assert regenerated_summary["best_epoch"] == 1
    assert regenerated_summary["best_valid"] is not None
    assert regenerated_summary["best_test"] is not None
    assert not list(save_dir.rglob("latest_epoch2.pt"))


def test_training_cli_rejects_resume_with_incompatible_config(tmp_path):
    save_dir = tmp_path / "resume_run"
    command = [
        sys.executable,
        "-m",
        "scripts.training.run",
        "--config",
        "configs/mock/template.yaml",
        "--save-dir",
        str(save_dir),
        "--seed",
        "1234",
        "--eval-interval",
        "1",
        "--max-train-batches",
        "1",
        "--max-eval-queries",
        "2",
        "--num-threads",
        "1",
        "--log-level",
        "ERROR",
    ]
    subprocess.run([*command, "--num-epochs", "1"], check=True)
    latest_checkpoint = next(save_dir.rglob("latest_epoch1.pt"))

    result = subprocess.run(
        [
            *command,
            "--seed",
            "4321",
            "--num-epochs",
            "2",
            "--resume-from",
            str(latest_checkpoint),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Checkpoint config is incompatible" in result.stderr
    assert "trainer_config.seed" in result.stderr


def test_training_cli_rejects_resume_with_incompatible_runtime_limits(tmp_path):
    save_dir = tmp_path / "resume_run"
    bounded_command = [
        sys.executable,
        "-m",
        "scripts.training.run",
        "--config",
        "configs/mock/template.yaml",
        "--save-dir",
        str(save_dir),
        "--seed",
        "1234",
        "--eval-interval",
        "1",
        "--max-train-batches",
        "1",
        "--max-eval-queries",
        "2",
        "--num-threads",
        "1",
        "--log-level",
        "ERROR",
    ]
    unbounded_command = [
        sys.executable,
        "-m",
        "scripts.training.run",
        "--config",
        "configs/mock/template.yaml",
        "--save-dir",
        str(save_dir),
        "--seed",
        "1234",
        "--eval-interval",
        "1",
        "--num-threads",
        "1",
        "--log-level",
        "ERROR",
    ]
    subprocess.run([*bounded_command, "--num-epochs", "1"], check=True)
    latest_checkpoint = next(save_dir.rglob("latest_epoch1.pt"))

    result = subprocess.run(
        [
            *unbounded_command,
            "--num-epochs",
            "2",
            "--resume-from",
            str(latest_checkpoint),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Checkpoint runtime limits are incompatible" in result.stderr
    assert "max_train_batches" in result.stderr


def test_training_cli_rejects_resume_when_checkpoint_exceeds_requested_epochs(tmp_path):
    save_dir = tmp_path / "resume_run"
    command = [
        sys.executable,
        "-m",
        "scripts.training.run",
        "--config",
        "configs/mock/template.yaml",
        "--save-dir",
        str(save_dir),
        "--seed",
        "1234",
        "--eval-interval",
        "1",
        "--max-train-batches",
        "1",
        "--max-eval-queries",
        "2",
        "--num-threads",
        "1",
        "--log-level",
        "ERROR",
    ]
    subprocess.run([*command, "--num-epochs", "2"], check=True)
    latest_checkpoint = next(save_dir.rglob("latest_epoch2.pt"))

    result = subprocess.run(
        [
            *command,
            "--num-epochs",
            "1",
            "--resume-from",
            str(latest_checkpoint),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "already completed epoch 2" in result.stderr
    assert "exceeds requested num_epochs=1" in result.stderr


def test_training_cli_rejects_resume_with_incompatible_checkpoint_provenance(tmp_path):
    save_dir = tmp_path / "resume_run"
    command = [
        sys.executable,
        "-m",
        "scripts.training.run",
        "--config",
        "configs/mock/template.yaml",
        "--save-dir",
        str(save_dir),
        "--seed",
        "1234",
        "--eval-interval",
        "1",
        "--max-train-batches",
        "1",
        "--max-eval-queries",
        "2",
        "--num-threads",
        "1",
        "--log-level",
        "ERROR",
    ]
    subprocess.run([*command, "--num-epochs", "1"], check=True)
    latest_checkpoint = next(save_dir.rglob("latest_epoch1.pt"))
    checkpoint = torch.load(latest_checkpoint, map_location="cpu", weights_only=False)
    checkpoint["run_state"]["source_state"]["git_diff_sha256"] = "not-the-current-diff"
    torch.save(checkpoint, latest_checkpoint)

    result = subprocess.run(
        [
            *command,
            "--num-epochs",
            "2",
            "--resume-from",
            str(latest_checkpoint),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Checkpoint source provenance is incompatible" in result.stderr
