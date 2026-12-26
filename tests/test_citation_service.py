"""
Purpose: Unit tests for backend-only citation extraction and validation (`citation_service.py`).
"""

from __future__ import annotations

from app.services.citation_service import extract_citation_labels, validate_and_resolve_citations
from app.services.context_builder import EvidenceItem


def _ev(label: str, doc_id: str, filename: str, page: int, chunk_id: str, page_range: str = "") -> EvidenceItem:
    return EvidenceItem(
        source_label=label,
        chunk_id=chunk_id,
        document_id=doc_id,
        filename=filename,
        page_number=page,
        page_range=page_range or str(page),
        section_heading="Section A",
        text="Evidence text.",
        final_rank=1,
        token_estimate=10,
    )


def test_extract_handles_grouped_repeated_and_case_variants() -> None:
    answer = "Point one [S1]. Point two [s2, S1]. Point three [S3][S2]. Point four 【S4】."
    assert extract_citation_labels(answer) == ["S1", "S2", "S3", "S4"]
    assert extract_citation_labels("No citations here.") == []


def test_valid_invalid_repeated_and_page_range_citations() -> None:
    ev_map = {
        "S1": _ev("S1", "doc_1", "DBMS.pdf", 12, "doc_1_c12"),
        "S2": _ev("S2", "doc_2", "SQL.pdf", 8, "doc_2_c08", page_range="8-9"),
    }
    answer = "DBMS reduces redundancy [S1]. See SQL [S2, S1] and fake [S99]."
    res = validate_and_resolve_citations(answer, ev_map)

    assert res.has_valid_citations is True
    assert [c.source_label for c in res.valid_citations] == ["S1", "S2"]
    assert res.invalid_labels == ["S99"]
    assert res.valid_citations[0].filename == "DBMS.pdf"
    assert res.valid_citations[0].page_number == 12
    assert res.valid_citations[1].page_range == "8-9"
    assert any("S99" in w for w in res.warnings)


def test_missing_citations_flagged_honestly_and_abstention_skips_warning() -> None:
    ev_map = {"S1": _ev("S1", "doc_1", "DBMS.pdf", 12, "doc_1_c12")}

    no_cite = validate_and_resolve_citations("Answer without source tags.", ev_map, expect_citations=True)
    assert no_cite.has_valid_citations is False
    assert no_cite.valid_citations == []
    assert any("did not include any valid source citations" in w for w in no_cite.warnings)

    abstain = validate_and_resolve_citations("I could not find this in the uploaded documents.", ev_map, expect_citations=False)
    assert abstain.valid_citations == []
    assert abstain.warnings == []
