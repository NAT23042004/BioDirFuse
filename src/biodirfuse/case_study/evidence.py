"""Offline, curated literature evidence for case-study candidates.

PharmGKB ships a curated relationships table (``<data_path>/raw/relationships.tsv``)
with columns ``Entity1_id, Entity1_name, Entity1_type, Entity2_id, Entity2_name,
Entity2_type, Evidence, Association, PK, PD, PMIDs``. The dataset entity IDs
(``PA...``) are exactly the IDs in ``entities.txt``, so this table lets the case
study (a) resolve cryptic accession IDs to human-readable names/types and
(b) label a predicted ``(query, candidate)`` pair as **literature-supported**
(with PMIDs) versus a **novel hypothesis** -- fully offline and reproducible.

For datasets without such a table (UMLS, the Disease-Gene/Protein-Chemical splits,
or the mock fixture) :func:`load_pharmgkb_evidence` returns ``None`` and callers
fall back to raw IDs with no curated evidence.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

RELATIONSHIPS_RELPATH = ("raw", "relationships.tsv")


@dataclass
class PharmGKBEvidence:
    """Name/type resolution and curated pair evidence from PharmGKB raw data."""

    id_to_name: dict[str, str] = field(default_factory=dict)
    id_to_type: dict[str, str] = field(default_factory=dict)
    # undirected pair (frozenset of two ids) -> {"association": str, "pmids": tuple[str, ...]}
    _pairs: dict[frozenset, dict] = field(default_factory=dict)

    def name(self, entity_id: str) -> str | None:
        """Human-readable name for an entity ID, or ``None`` if unknown."""
        return self.id_to_name.get(entity_id)

    def entity_type(self, entity_id: str) -> str | None:
        return self.id_to_type.get(entity_id)

    def support(self, entity_a: str, entity_b: str) -> tuple[bool, tuple[str, ...], str | None]:
        """Return ``(is_supported, pmids, association)`` for an unordered pair.

        ``is_supported`` is True iff the curated table contains this entity pair
        (in either order); ``pmids`` are the de-duplicated PubMed IDs and
        ``association`` the curated label (e.g. ``associated``), if any.
        """
        rec = self._pairs.get(frozenset((entity_a, entity_b)))
        if rec is None:
            return False, (), None
        return True, rec["pmids"], rec.get("association")


def load_pharmgkb_evidence(data_path: str | Path) -> PharmGKBEvidence | None:
    """Load the PharmGKB curated table under ``data_path/raw/relationships.tsv``.

    Returns ``None`` when the file is absent (so non-PharmGKB datasets no-op).
    """
    path = Path(data_path).joinpath(*RELATIONSHIPS_RELPATH)
    if not path.exists():
        return None

    ev = PharmGKBEvidence()
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            for side in ("1", "2"):
                eid = (row.get(f"Entity{side}_id") or "").strip()
                if not eid:
                    continue
                ev.id_to_name.setdefault(eid, (row.get(f"Entity{side}_name") or "").strip() or eid)
                ev.id_to_type.setdefault(eid, (row.get(f"Entity{side}_type") or "").strip())
            e1 = (row.get("Entity1_id") or "").strip()
            e2 = (row.get("Entity2_id") or "").strip()
            if not e1 or not e2:
                continue
            key = frozenset((e1, e2))
            pmids = [p.strip() for p in (row.get("PMIDs") or "").replace(";", ",").split(",") if p.strip()]
            rec = ev._pairs.setdefault(key, {"association": (row.get("Association") or "").strip() or None, "pmids": set()})
            rec["pmids"].update(pmids)
    # freeze pmid sets to sorted tuples for stable output
    for rec in ev._pairs.values():
        rec["pmids"] = tuple(sorted(rec["pmids"]))
    return ev
