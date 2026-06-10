"""Lightweight tests that run without downloading the embedding model.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.etl import MAX_DOC_CHARS, build_documents, load_claims  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_claims.csv"


def test_load_claims_has_rows():
    df = load_claims(DATA)
    assert len(df) > 0
    assert df["claim_id"].is_unique


def test_documents_are_built_for_every_claim():
    df = load_claims(DATA)
    docs = build_documents(DATA)
    assert len(docs) == len(df)


def test_documents_respect_context_budget():
    for doc in build_documents(DATA):
        assert len(doc.text) <= MAX_DOC_CHARS


def test_document_contains_key_fields():
    doc = build_documents(DATA)[0]
    assert doc.doc_id in doc.text
    assert doc.metadata["claim_type"]
    assert doc.metadata["claim_status"]


def test_open_claims_say_open():
    docs = build_documents(DATA)
    open_docs = [d for d in docs if d.metadata["claim_status"] == "Open"]
    assert open_docs, "fixture should contain open claims"
    for d in open_docs:
        assert "remains open" in d.text
