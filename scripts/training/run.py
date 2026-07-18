"""Backwards-compatible shim. Training now lives in biodirfuse.cli.train."""
import torch  # noqa: F401  (re-exported for `scripts.training.run.torch.*` monkeypatches)

from biodirfuse.cli.train import (
    _checkpoint_epoch,
    _configure_device,
    _data_fingerprint_key,
    _restored_run_state,
    _source_fingerprint,
    _validate_resume_epoch_budget,
    _validate_resume_provenance,
    _validate_resume_runtime_limits,
    main,
)

__all__ = [
    "_checkpoint_epoch",
    "_configure_device",
    "_data_fingerprint_key",
    "_restored_run_state",
    "_source_fingerprint",
    "_validate_resume_epoch_budget",
    "_validate_resume_provenance",
    "_validate_resume_runtime_limits",
    "main",
]

if __name__ == "__main__":
    main()
