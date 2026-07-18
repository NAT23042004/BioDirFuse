from pathlib import Path
from typing import List

from loguru import logger


def get_raw_relations(data_path: Path) -> List[str]:
    """
    Implements Approach 2: Use metadata if available, fallback to scanning.
    """
    rel_file = data_path / "relations.txt"

    # 1. Check for relations.txt (Authoritative Metadata)
    if rel_file.exists():
        logger.info(f"Using existing metadata from {rel_file}")
        with open(rel_file) as f:
            return [line.strip() for line in f if line.strip()]

    # 2. Fallback: Scan triples (Robust discovery)
    logger.warning(f"No relations.txt found at {data_path}. Scanning triples and background knowledge...")
    relations = set()

    # Files to scan
    files_to_scan = [data_path / "train.txt", data_path / "valid.txt", data_path / "test.txt"]

    # Include all files in background_knowledge/ if the directory exists
    bg_dir = data_path / "background_knowledge"
    if bg_dir.exists():
        files_to_scan.extend(bg_dir.glob("*.txt"))

    for split_path in files_to_scan:
        if split_path.exists():
            with open(split_path) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 3:
                        relations.add(parts[1])

    return sorted(list(relations))
