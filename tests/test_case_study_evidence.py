"""Tests for offline PharmGKB curated-evidence resolution."""

from __future__ import annotations

from biodirfuse.case_study.evidence import load_pharmgkb_evidence

HEADER = "Entity1_id\tEntity1_name\tEntity1_type\tEntity2_id\tEntity2_name\tEntity2_type\tEvidence\tAssociation\tPK\tPD\tPMIDs"


def _write_table(tmp_path, rows: list[str]) -> str:
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "relationships.tsv").write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return str(tmp_path)


def test_load_returns_none_when_table_absent(tmp_path):
    assert load_pharmgkb_evidence(tmp_path) is None


def test_resolves_names_types_and_pair_support(tmp_path):
    data_path = _write_table(
        tmp_path,
        [
            "PA31744\tNQO1\tGene\tPA10804\timatinib\tChemical\tVariantAnnotation\tambiguous\t\tPD\t30237583,17400324",
            "PA1\tBRCA1\tGene\tPA2\tcisplatin\tChemical\tClinicalAnnotation\tassociated\t\t\t12345678",
        ],
    )
    ev = load_pharmgkb_evidence(data_path)
    assert ev is not None
    # name + type resolution
    assert ev.name("PA31744") == "NQO1"
    assert ev.entity_type("PA10804") == "Chemical"
    assert ev.name("PA_unknown") is None
    # pair support is order-independent, with de-duplicated sorted PMIDs
    supported, pmids, assoc = ev.support("PA10804", "PA31744")
    assert supported is True
    assert pmids == ("17400324", "30237583")
    assert assoc == "ambiguous"
    # a pair not in the table is unsupported (novel hypothesis)
    supported, pmids, assoc = ev.support("PA31744", "PA2")
    assert supported is False and pmids == () and assoc is None
