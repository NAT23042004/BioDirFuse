"""Registry of trained datasets and a lazy predictor manager.

Each dataset maps to a config + checkpoint, resolved from environment variables
so a dataset becomes available the moment its checkpoint is configured -- no code
change. Availability checks never trigger a Hub download; only an actual load
(via PredictorManager.get) does.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

from biodirfuse.case_study.inference import CaseStudyPredictor


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    default_config: str
    env_prefix: str


REGISTRY: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        "disgenet",
        "Disease–Gene (DisGeNet)",
        "configs/disgenet/default.yaml",
        "DISGENET",
    ),
    DatasetSpec("stitch", "Protein–Chemical (STITCH)", "configs/stitch/default.yaml", "STITCH"),
    DatasetSpec("pharmgkb", "PharmGKB", "configs/pharmgkb/default.yaml", "PHARMGKB"),
    DatasetSpec("umls", "UMLS", "configs/umls/default.yaml", "UMLS"),
    # Self-contained demo/smoke entry: appears only when CASE_STUDY_MOCK_CHECKPOINT is set,
    # so it never shows on a Space configured with real checkpoints. Its config
    # (configs/mock/template.yaml) is loadable out of the box, so a checkpoint trained via
    # `biodirfuse-train --config configs/mock/template.yaml` drives the demo with no external
    # data or filled-in config — see the README "Interactive demo" section. The four dataset
    # configs above ship as redacted skeletons (blanked), so they require a filled-in _CONFIG.
    DatasetSpec("mock", "Mock (bundled smoke dataset)", "configs/mock/template.yaml", "MOCK"),
)


def get_spec(key: str) -> DatasetSpec:
    for spec in REGISTRY:
        if spec.key == key:
            return spec
    raise KeyError(f"Unknown dataset key: {key}")


def _env(prefix: str, name: str) -> str | None:
    return os.getenv(f"CASE_STUDY_{prefix}_{name}") or None


def resolve_config(spec: DatasetSpec) -> str:
    explicit = _env(spec.env_prefix, "CONFIG")
    if explicit:
        return explicit
    if spec.key == "disgenet":
        bare = os.getenv("CASE_STUDY_CONFIG")
        if bare:
            return bare
    return spec.default_config


def _has_hf(prefix: str) -> bool:
    return bool(_env(prefix, "HF_REPO") and _env(prefix, "HF_FILENAME"))


def is_available(spec: DatasetSpec) -> bool:
    if _env(spec.env_prefix, "CHECKPOINT"):
        return True
    if _has_hf(spec.env_prefix):
        return True
    if spec.key == "disgenet":
        if os.getenv("CASE_STUDY_CHECKPOINT"):
            return True
        if os.getenv("CASE_STUDY_HF_REPO") and os.getenv("CASE_STUDY_HF_FILENAME"):
            return True
    return False


def resolve_checkpoint(spec: DatasetSpec) -> str | None:
    explicit = _env(spec.env_prefix, "CHECKPOINT")
    if explicit:
        return explicit
    if _has_hf(spec.env_prefix):
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=_env(spec.env_prefix, "HF_REPO"),
            filename=_env(spec.env_prefix, "HF_FILENAME"),
            repo_type=_env(spec.env_prefix, "HF_REPO_TYPE") or "model",
            # Download public checkpoints anonymously by default. A stray/expired ambient
            # HF_TOKEN (or an OAuth token on a Space) otherwise gets sent and fails signature
            # verification, making even a *public* repo return "Repository Not Found". Set
            # CASE_STUDY[_<KEY>]_HF_TOKEN to opt into an explicit token for private repos.
            token=_env(spec.env_prefix, "HF_TOKEN") or os.getenv("CASE_STUDY_HF_TOKEN") or False,
        )
    if spec.key == "disgenet":
        bare = os.getenv("CASE_STUDY_CHECKPOINT")
        if bare:
            return bare
        repo = os.getenv("CASE_STUDY_HF_REPO")
        filename = os.getenv("CASE_STUDY_HF_FILENAME")
        if repo and filename:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(
                repo_id=repo,
                filename=filename,
                repo_type=os.getenv("CASE_STUDY_HF_REPO_TYPE") or "model",
                token=os.getenv("CASE_STUDY_HF_TOKEN") or False,
            )
    return None


def available_specs() -> list[DatasetSpec]:
    return [spec for spec in REGISTRY if is_available(spec)]


class PredictorManager:
    """Lazily load and cache one CaseStudyPredictor per dataset key."""

    def __init__(self, device: str | None = None, specs: tuple[DatasetSpec, ...] = REGISTRY) -> None:
        self.device = device if device is not None else os.getenv("CASE_STUDY_DEVICE", "cpu")
        self._specs = specs
        self._cache: dict[str, CaseStudyPredictor] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()

    def _spec(self, key: str) -> DatasetSpec:
        for spec in self._specs:
            if spec.key == key:
                return spec
        raise KeyError(f"Unknown dataset key: {key}")

    def available_datasets(self) -> list[DatasetSpec]:
        return [spec for spec in self._specs if is_available(spec)]

    def _lock_for(self, key: str) -> threading.Lock:
        with self._registry_lock:
            return self._locks.setdefault(key, threading.Lock())

    def get(self, key: str) -> CaseStudyPredictor:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        with self._lock_for(key):
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            spec = self._spec(key)
            predictor = CaseStudyPredictor.from_artifacts(
                config_path=resolve_config(spec),
                checkpoint_path=resolve_checkpoint(spec),
                device=self.device,
                require_checkpoint=True,
                allow_legacy_without_data_loader_state=True,
            )
            self._cache[key] = predictor
            return predictor

    def try_get(self, key: str) -> tuple[CaseStudyPredictor | None, str]:
        try:
            return self.get(key), ""
        except Exception as exc:  # surface a friendly status instead of crashing the UI
            return None, f"Failed to load dataset '{key}': {exc}"
