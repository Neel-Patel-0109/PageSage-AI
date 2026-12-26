"""
Purpose: Unit and concurrency tests for `app/services/bm25_retriever.py`.

Covers Unicode/technical tokenization, exact keyword & status-code retrieval,
filter-before-top-K, refresh/delete/restart from ChromaDB, empty corpus/query,
and concurrent reads during atomic index rebuilds.
"""

from __future__ import annotations

import threading
from pathlib import Path

from app.schemas import ChunkRecord
from app.services.bm25_retriever import BM25Retriever, tokenize_text
from app.services.vector_store import VectorStore


def _rec(cid: str, doc_id: str, filename: str, page: int, text: str, subject: str = "") -> dict:
    return {
        "chunk_id": cid,
        "text": text,
        "metadata": {
            "document_id": doc_id,
            "filename": filename,
            "page_number": page,
            "page_range": str(page),
            "chunk_index": page,
            "section_heading": "Sec",
            "content_type": "text",
            "extraction_method": "pymupdf",
            "subject": subject,
            "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        },
    }


def test_unicode_and_technical_tokenization() -> None:
    sample = "Use C++ or C# with HTTP/2, GPT-4, Python 3.11! Fee: ₹540 (100%). ગુજરાતી અને हिंदी पाठ."
    tokens = tokenize_text(sample)
    for expected in ("c++", "c#", "http/2", "gpt-4", "python", "3.11", "₹540", "100%", "ગુજરાતી", "અને", "हिंदी", "पाठ"):
        assert expected in tokens, f"Missing token {expected!r} in {tokens}"
    assert tokenize_text("") == []
    assert tokenize_text("   ") == []


def test_exact_keyword_status_codes_numbers_and_unicode_search() -> None:
    retriever = BM25Retriever()
    retriever.rebuild_from_records(
        [
            _rec("c1", "d1", "http.pdf", 1, "HTTP 401 means Unauthorized authentication required."),
            _rec("c2", "d1", "http.pdf", 2, "HTTP 403 means Forbidden access denied."),
            _rec("c3", "d2", "fees.pdf", 3, "Tuition fee is ₹540 with 18% GST dated 2026-05-01."),
            _rec("c4", "d3", "multi.pdf", 4, "ગુજરાતી નોંધ અને हिंदी सारांश."),
        ]
    )

    r_403 = retriever.search("HTTP 403 Forbidden", top_k=2)
    assert r_403 and r_403[0].chunk_id == "c2"
    assert r_403[0].page_number == 2

    r_fee = retriever.search("₹540 2026-05-01", top_k=2)
    assert r_fee and r_fee[0].chunk_id == "c3"

    r_uni = retriever.search("ગુજરાતી", top_k=2)
    assert r_uni and r_uni[0].chunk_id == "c4"

    # Non-matching query returns empty list (no zero-score junk)
    assert retriever.search("quantumbanana999") == []
    assert retriever.search("   ") == []


def test_filter_before_top_k_finds_all_eligible_matches() -> None:
    records = [
        _rec(f"a_{i}", "doc_a", "a.pdf", i, "Python inheritance Python Python inheritance.")
        for i in range(1, 16)
    ] + [
        _rec("b_1", "doc_b", "b.pdf", 5, "Python inheritance example inside doc_b."),
        _rec("b_2", "doc_b", "b.pdf", 6, "Another Python note in doc_b."),
    ]
    retriever = BM25Retriever()
    retriever.rebuild_from_records(records)

    # Without filter, doc_a dominates top 2
    all_top = retriever.search("Python inheritance", top_k=2)
    assert all(r.document_id == "doc_a" for r in all_top)

    # WITH filter on doc_b, filter happens FIRST so b_1 & b_2 are returned!
    filtered = retriever.search("Python inheritance", top_k=5, document_ids=["doc_b"])
    assert [r.document_id for r in filtered] == ["doc_b", "doc_b"]
    assert filtered[0].chunk_id == "b_1"
    assert filtered[0].page_number == 5


def test_refresh_delete_and_rebuild_from_persistent_chromadb(tmp_path: Path) -> None:
    store = VectorStore(
        tmp_path / "chroma_bm25",
        embedding_dim=4,
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        normalized=True,
    )
    chunks = [
        ChunkRecord(
            chunk_id="d1_c1", document_id="doc_1", filename="py.pdf",
            chunk_index=1, page_number=1, page_range="1",
            text="Python 3.11 introduces faster startup.", token_count=5,
        ),
        ChunkRecord(
            chunk_id="d2_c1", document_id="doc_2", filename="sql.pdf",
            chunk_index=1, page_number=2, page_range="2",
            text="SQL ACID properties ensure reliable transactions.", token_count=6,
        ),
    ]
    store.upsert_chunks(chunks, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    retriever = BM25Retriever(batch_size=1)  # force multi-batch reading
    assert retriever.rebuild_from_vector_store(store) == 2
    assert retriever.is_ready is True
    assert retriever.chunk_count == 2

    # Delete doc_1 from BM25 & ChromaDB -> doc_2 remains searchable
    assert retriever.remove_document("doc_1") == 1
    assert retriever.search("Python 3.11") == []
    assert retriever.search("ACID")[0].document_id == "doc_2"

    # Simulate restart: brand-new BM25Retriever rebuilt from ChromaDB
    store.delete_document("doc_1")
    restarted = BM25Retriever()
    assert restarted.rebuild_from_vector_store(store) == 1
    assert restarted.search("Python 3.11") == []
    assert restarted.search("ACID")[0].filename == "sql.pdf"


def test_empty_corpus_and_concurrent_rebuild_reads() -> None:
    empty = BM25Retriever()
    assert empty.search("hello") == []
    assert empty.rebuild_from_records([]) == 0
    assert empty.search("hello") == []

    retriever = BM25Retriever()
    recs = [_rec(f"c{i}", "d1", "doc.pdf", i, f"Token alpha item {i}") for i in range(1, 20)]
    retriever.rebuild_from_records(recs)

    errors: list[Exception] = []

    def reader():
        try:
            for _ in range(30):
                res = retriever.search("alpha", top_k=5)
                assert all(r.document_id == "d1" for r in res)
        except Exception as exc:
            errors.append(exc)

    def writer():
        try:
            for _ in range(10):
                retriever.rebuild_from_records(recs)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader), threading.Thread(target=reader), threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_dotted_abbreviations_and_query_compound_bigrams() -> None:
    # Dotted alphabetic abbreviations emit dot-split sub-parts while preserving technical versions/IDs
    sr_tokens = tokenize_text("sr.no. 20 Python 3.11 C++ REF-12345")
    assert "sr.no" in sr_tokens
    assert "sr" in sr_tokens
    assert "no" in sr_tokens
    assert "20" in sr_tokens
    assert "3.11" in sr_tokens and "3" not in sr_tokens
    assert "c++" in sr_tokens
    assert "ref-12345" in sr_tokens

    st_tokens = tokenize_text("Use st.sidebar for navigation.")
    assert "st.sidebar" in st_tokens
    assert "sidebar" in st_tokens

    retriever = BM25Retriever()
    retriever.rebuild_from_records(
        [
            _rec("r_sr", "d1", "py.pdf", 8, "| Sr.\nNo. | Question |\n| 20 | Explain tuple unpacking. |"),
            _rec("r_bar", "d2", "plots.pdf", 3, "Matplotlib bar chart plotting guide."),
            _rec("r_bar2", "d2", "plots.pdf", 4, "Horizontal bar graph styling reference."),
            _rec("r_sb", "d2", "streamlit.pdf", 1, "Add widgets with st.sidebar.selectbox in Streamlit."),
        ]
    )

    sr_hits = retriever.search("give me about the sr.no. 20", top_k=2)
    assert sr_hits and sr_hits[0].chunk_id == "r_sr"

    sb_hits = retriever.search("how to make side bar", top_k=2)
    assert sb_hits and sb_hits[0].chunk_id == "r_sb"


def test_query_stopwords_and_exact_phrase_bigram_boost() -> None:
    retriever = BM25Retriever()
    retriever.rebuild_from_records(
        [
            _rec(
                "noise_scattered",
                "d1",
                "pb.pdf",
                34,
                "Please give me a note about this 2 part question in section 6 with Example 1 input valid.",
            ),
            _rec(
                "ex6_part2",
                "d2",
                "streamlit.pdf",
                4,
                "[Document: Unit-10_Streamlit_Notes.pdf | Part 2: Input Widgets > Example 6: Date, Time & File Uploader]\n"
                "uploaded_file = st.file_uploader('Upload CSV')",
            ),
        ]
    )
    hits = retriever.search("give me about example 6 in part 2", top_k=2)
    assert hits and hits[0].chunk_id == "ex6_part2"
