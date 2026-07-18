from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DATASET_FILES = {
    "entities": "entities.txt",
    "relations": "relations.txt",
    "train": "train.txt",
    "valid": "valid.txt",
    "test": "test.txt",
}


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def file_fingerprint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "size_bytes": None,
            "rows": None,
            "sha256": None,
        }

    sha256 = hashlib.sha256()
    rows = 0
    with path.open("rb") as f:
        for line in f:
            rows += 1
            sha256.update(line)

    return {
        "path": str(path),
        "exists": True,
        "size_bytes": path.stat().st_size,
        "rows": rows,
        "sha256": sha256.hexdigest(),
    }


def dataset_fingerprints(data_loader_config: Any) -> dict[str, Any]:
    data_path = Path(_config_value(data_loader_config, "data_path"))
    files: dict[str, dict[str, Any]] = {}

    for role, file_name in DATASET_FILES.items():
        files[role] = file_fingerprint(data_path / file_name)

    for file_name in _config_value(data_loader_config, "BKG_list", None) or []:
        files[f"bkg:{file_name}"] = file_fingerprint(data_path / file_name)

    return {
        "data_path": str(data_path),
        "files": files,
    }


def _git_output(args: list[str], cwd: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _sha256_text(value: str) -> str | None:
    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _untracked_fingerprint(root: Path) -> tuple[list[str], str | None]:
    raw_files = _git_output(["ls-files", "--others", "--exclude-standard"], root) or ""
    files = sorted(file_name for file_name in raw_files.splitlines() if file_name)
    if not files:
        return [], None

    sha256 = hashlib.sha256()
    hashed_any = False
    for file_name in files:
        path = root / file_name
        if not path.is_file():
            continue
        hashed_any = True
        sha256.update(file_name.encode("utf-8"))
        sha256.update(b"\0")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha256.update(chunk)

    return files, sha256.hexdigest() if hashed_any else None


def source_state(cwd: str | Path | None = None) -> dict[str, Any]:
    cwd_path = Path.cwd() if cwd is None else Path(cwd)
    git_root = _git_output(["rev-parse", "--show-toplevel"], cwd_path)
    if git_root is None:
        return {
            "git_available": False,
            "git_root": None,
            "git_commit": None,
            "git_branch": None,
            "git_dirty": None,
            "git_status_short": [],
            "git_diff_sha256": None,
            "git_untracked_files": [],
            "git_untracked_sha256": None,
        }

    root = Path(git_root)
    status = _git_output(["status", "--short"], root) or ""
    diff = _git_output(["diff", "--binary", "HEAD", "--"], root) or ""
    untracked_files, untracked_sha256 = _untracked_fingerprint(root)
    return {
        "git_available": True,
        "git_root": git_root,
        "git_commit": _git_output(["rev-parse", "HEAD"], root),
        "git_branch": _git_output(["branch", "--show-current"], root),
        "git_dirty": bool(status),
        "git_status_short": status.splitlines(),
        "git_diff_sha256": _sha256_text(diff),
        "git_untracked_files": untracked_files,
        "git_untracked_sha256": untracked_sha256,
    }
