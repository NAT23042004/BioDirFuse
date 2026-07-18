from __future__ import annotations

import os

import torch

import biodirfuse.case_study.datasets as ds
from biodirfuse.case_study import (
    REGISTRY as ExportedRegistry,
)
from biodirfuse.case_study import (
    CaseStudyPredictor,
)
from biodirfuse.case_study import (
    DatasetSpec as ExportedSpec,
)
from biodirfuse.case_study import (
    PredictorManager as ExportedManager,
)
from biodirfuse.case_study.datasets import (
    DatasetSpec,
    PredictorManager,
    available_specs,
    get_spec,
    is_available,
    resolve_checkpoint,
    resolve_config,
)
from biodirfuse.config.parser import load_config

MOCK = DatasetSpec("mock", "Mock", "configs/mock/template.yaml", "MOCK")


def _clear_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("CASE_STUDY_"):
            monkeypatch.delenv(key, raising=False)


def test_registry_has_expected_datasets():
    assert {s.key for s in ds.REGISTRY} == {"disgenet", "stitch", "pharmgkb", "umls", "mock"}
    assert get_spec("stitch").label == "Protein–Chemical (STITCH)"


def test_resolve_config_prefers_env_then_default(monkeypatch):
    _clear_env(monkeypatch)
    assert resolve_config(MOCK) == "configs/mock/template.yaml"
    monkeypatch.setenv("CASE_STUDY_MOCK_CONFIG", "configs/other.yaml")
    assert resolve_config(MOCK) == "configs/other.yaml"


def test_disgenet_config_honors_bare_env(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("CASE_STUDY_CONFIG", "configs/bare.yaml")
    assert resolve_config(get_spec("disgenet")) == "configs/bare.yaml"
    # non-disgenet does not pick up the bare var
    assert resolve_config(MOCK) == "configs/mock/template.yaml"


def test_is_available_requires_checkpoint_config(monkeypatch):
    _clear_env(monkeypatch)
    assert is_available(MOCK) is False
    monkeypatch.setenv("CASE_STUDY_MOCK_CHECKPOINT", "/tmp/x.pt")
    assert is_available(MOCK) is True


def test_is_available_via_hf_vars_without_download(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("CASE_STUDY_MOCK_HF_REPO", "user/repo")
    monkeypatch.setenv("CASE_STUDY_MOCK_HF_FILENAME", "m.pt")
    assert is_available(MOCK) is True  # no network call


def test_disgenet_available_via_bare_vars(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("CASE_STUDY_CHECKPOINT", "/tmp/d.pt")
    assert is_available(get_spec("disgenet")) is True


def test_resolve_checkpoint_explicit_path(monkeypatch):
    _clear_env(monkeypatch)
    assert resolve_checkpoint(MOCK) is None
    monkeypatch.setenv("CASE_STUDY_MOCK_CHECKPOINT", "/tmp/m.pt")
    assert resolve_checkpoint(MOCK) == "/tmp/m.pt"


def test_resolve_checkpoint_hf_download_is_lazy(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("CASE_STUDY_MOCK_HF_REPO", "user/repo")
    monkeypatch.setenv("CASE_STUDY_MOCK_HF_FILENAME", "m.pt")
    calls = {}

    def fake_download(repo_id, filename, repo_type="model", token=None):
        calls["args"] = (repo_id, filename, repo_type)
        calls["token"] = token
        return "/downloaded/m.pt"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    assert resolve_checkpoint(MOCK) == "/downloaded/m.pt"
    # Public checkpoints download anonymously (token=False) unless CASE_STUDY_HF_TOKEN is set,
    # so a bad ambient HF_TOKEN can't break a public repo.
    assert calls["token"] is False
    assert calls["args"] == ("user/repo", "m.pt", "model")


def test_available_specs_filters(monkeypatch):
    _clear_env(monkeypatch)
    assert available_specs() == []
    monkeypatch.setenv("CASE_STUDY_DISGENET_CHECKPOINT", "/tmp/d.pt")
    assert [s.key for s in available_specs()] == ["disgenet"]


MOCK_CONFIG = "configs/mock/template.yaml"


def _write_mock_checkpoint(tmp_path) -> str:
    predictor = CaseStudyPredictor.from_artifacts(config_path=MOCK_CONFIG, device="cpu")
    config = load_config(MOCK_CONFIG)
    config.trainer.device = "cpu"
    config.trainer.use_amp = False
    payload = {
        "model_state_dict": predictor.model.state_dict(),
        "data_loader_state": predictor.data_loader.state_dict(),
        "data_loader_config": config.data_loader.model_dump(),
        "model_config": config.model.model_dump(),
        "trainer_config": config.trainer.model_dump(),
    }
    path = tmp_path / "mock.pt"
    torch.save(payload, path)
    return str(path)


def test_manager_lazy_loads_and_caches(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("CASE_STUDY_MOCK_CHECKPOINT", _write_mock_checkpoint(tmp_path))
    manager = PredictorManager(device="cpu", specs=(MOCK,))

    assert [s.key for s in manager.available_datasets()] == ["mock"]
    first = manager.get("mock")
    second = manager.get("mock")
    assert first is second  # cached, loaded once
    assert first.predict(entity="gen1", relation="inverse:disease_gene", top_k=3)


def test_manager_try_get_reports_error_for_unavailable(monkeypatch):
    _clear_env(monkeypatch)
    manager = PredictorManager(device="cpu", specs=(MOCK,))
    predictor, status = manager.try_get("mock")
    assert predictor is None
    assert "mock" in status.lower()


def test_public_exports():
    assert ExportedSpec is DatasetSpec
    assert ExportedManager is PredictorManager
    assert len(ExportedRegistry) == 5
