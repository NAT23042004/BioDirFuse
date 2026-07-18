from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

SPLIT_NAMES = ("train", "valid", "test")


Triple = tuple[str, str, str]


@dataclass(frozen=True)
class SplitStats:
    name: str
    lines: int
    unique_triples: int
    duplicate_triples: int


@dataclass(frozen=True)
class DatasetAuditReport:
    dataset_dir: str
    background_files: list[str]
    splits: list[SplitStats]
    exact_overlaps: dict[str, int]
    reverse_pair_overlaps: dict[str, int]
    background_exact_overlaps: dict[str, int]
    background_reverse_pair_overlaps: dict[str, int]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["splits"] = [asdict(split) for split in self.splits]
        return data


def _read_triples(path: Path) -> list[Triple]:
    triples: list[Triple] = []
    if not path.exists():
        return triples

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "\t" in line:
            parts = line.split("\t")
        else:
            parts = line.split()
        if len(parts) < 3:
            continue
        triples.append((parts[0], parts[1], parts[2]))
    return triples


def _unique_triples(triples: Iterable[Triple]) -> set[Triple]:
    return set(triples)


def _reverse_pair_set(triples: Iterable[Triple]) -> set[tuple[str, str]]:
    return {(head, tail) for head, _, tail in triples}


def _count_reverse_pair_overlap(left: Iterable[Triple], right: Iterable[Triple]) -> int:
    left_pairs = _reverse_pair_set(left)
    right_pairs = _reverse_pair_set(right)
    return sum(1 for head, tail in left_pairs if (tail, head) in right_pairs)


def audit_dataset_dir(dataset_dir: str | Path) -> DatasetAuditReport:
    dataset_path = Path(dataset_dir)
    split_rows = {split: _read_triples(dataset_path / f"{split}.txt") for split in SPLIT_NAMES}
    split_sets = {split: _unique_triples(rows) for split, rows in split_rows.items()}

    background_dir = dataset_path / "background_knowledge"
    background_files = sorted(path.name for path in background_dir.glob("*.txt")) if background_dir.exists() else []
    background_rows: list[Triple] = []
    for filename in background_files:
        background_rows.extend(_read_triples(background_dir / filename))
    background_set = _unique_triples(background_rows)

    split_stats = [
        SplitStats(
            name=split,
            lines=len(rows),
            unique_triples=len(split_sets[split]),
            duplicate_triples=len(rows) - len(split_sets[split]),
        )
        for split, rows in split_rows.items()
    ]

    exact_overlaps: dict[str, int] = {}
    reverse_pair_overlaps: dict[str, int] = {}
    for left, right in combinations(SPLIT_NAMES, 2):
        key = f"{left}__{right}"
        exact_overlaps[key] = len(split_sets[left] & split_sets[right])
        reverse_pair_overlaps[key] = _count_reverse_pair_overlap(split_sets[left], split_sets[right])

    background_exact_overlaps = {split: len(background_set & split_sets[split]) for split in SPLIT_NAMES}
    background_reverse_pair_overlaps = {
        split: _count_reverse_pair_overlap(background_set, split_sets[split]) for split in SPLIT_NAMES
    }

    return DatasetAuditReport(
        dataset_dir=str(dataset_path),
        background_files=background_files,
        splits=split_stats,
        exact_overlaps=exact_overlaps,
        reverse_pair_overlaps=reverse_pair_overlaps,
        background_exact_overlaps=background_exact_overlaps,
        background_reverse_pair_overlaps=background_reverse_pair_overlaps,
    )


def build_markdown_report(report: DatasetAuditReport) -> str:
    lines = [
        f"# Dataset Audit: `{Path(report.dataset_dir).name}`",
        "",
        f"- Dataset directory: `{report.dataset_dir}`",
        f"- Background files: {', '.join(f'`{name}`' for name in report.background_files) if report.background_files else 'None'}",
        "",
        "## Split Stats",
        "",
        "| Split | Lines | Unique | Duplicates |",
        "| --- | ---: | ---: | ---: |",
    ]

    for split in report.splits:
        lines.append(f"| `{split.name}` | {split.lines} | {split.unique_triples} | {split.duplicate_triples} |")

    lines.extend(
        [
            "",
            "## Exact Overlap",
            "",
            "| Pair | Overlap |",
            "| --- | ---: |",
        ]
    )
    for pair, count in sorted(report.exact_overlaps.items()):
        lines.append(f"| `{pair}` | {count} |")

    lines.extend(
        [
            "",
            "## Reverse Pair Overlap",
            "",
            "| Pair | Overlap |",
            "| --- | ---: |",
        ]
    )
    for pair, count in sorted(report.reverse_pair_overlaps.items()):
        lines.append(f"| `{pair}` | {count} |")

    lines.extend(
        [
            "",
            "## Background Overlap",
            "",
            "| Split | Exact | Reverse Pair |",
            "| --- | ---: | ---: |",
        ]
    )
    for split in SPLIT_NAMES:
        lines.append(
            f"| `{split}` | {report.background_exact_overlaps[split]} | {report.background_reverse_pair_overlaps[split]} |"
        )

    return "\n".join(lines) + "\n"
