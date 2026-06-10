"""ETL pipeline: transform structured insurance claims records into
LLM-ready textual documents for embedding and retrieval.

Each row of the claims dataset is converted into a compact natural-language
document. Documents are kept short and self-contained so that several can fit
inside the LLM context window during retrieval-augmented generation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Approximate token budget per document (≈ 4 chars per token heuristic).
MAX_DOC_CHARS = 1200


@dataclass
class ClaimDocument:
    """A single LLM-ready document derived from one claims record."""

    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _fmt_money(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "not yet determined"
    try:
        return f"£{float(value):,.2f}"
    except (TypeError, ValueError):
        return "not yet determined"


def _fmt_date(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() in ("", "nan", "NaT"):
        return "n/a"
    return str(value)


def row_to_document(row: pd.Series) -> ClaimDocument:
    """Serialise one structured claims row into a natural-language document."""
    text = (
        f"Claim {row['claim_id']} under policy {row['policy_number']} is a "
        f"{row['claim_type']} insurance claim with status '{row['claim_status']}'. "
        f"It was filed on {_fmt_date(row['date_filed'])}"
    )
    closed = _fmt_date(row.get("date_closed"))
    text += f" and closed on {closed}. " if closed != "n/a" else " and remains open. "

    text += (
        f"The claimed amount is {_fmt_money(row['claim_amount'])} and the settled "
        f"amount is {_fmt_money(row.get('settled_amount'))}. "
        f"The policyholder is {row['policyholder_name']}, aged {row['policyholder_age']}, "
        f"located in {row['region']}. "
        f"Incident description: {row['incident_description']}. "
        f"Adjuster notes: {row['adjuster_notes']}."
    )

    # Context-window control: hard truncation guard for unusually long records.
    if len(text) > MAX_DOC_CHARS:
        text = text[: MAX_DOC_CHARS - 3] + "..."

    return ClaimDocument(
        doc_id=str(row["claim_id"]),
        text=text,
        metadata={
            "claim_id": str(row["claim_id"]),
            "policy_number": str(row["policy_number"]),
            "claim_type": str(row["claim_type"]),
            "claim_status": str(row["claim_status"]),
            "region": str(row["region"]),
            "claim_amount": float(row["claim_amount"]) if pd.notna(row["claim_amount"]) else None,
        },
    )


def load_claims(csv_path: str | Path) -> pd.DataFrame:
    """Extract: load and lightly validate the structured claims dataset."""
    df = pd.read_csv(csv_path)
    required = {
        "claim_id",
        "policy_number",
        "claim_type",
        "claim_status",
        "date_filed",
        "claim_amount",
        "policyholder_name",
        "policyholder_age",
        "region",
        "incident_description",
        "adjuster_notes",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Claims dataset missing required columns: {sorted(missing)}")
    df = df.drop_duplicates(subset="claim_id").reset_index(drop=True)
    logger.info("Loaded %d claims records from %s", len(df), csv_path)
    return df


def build_documents(csv_path: str | Path) -> list[ClaimDocument]:
    """Run the full ETL: extract structured records, transform into documents."""
    df = load_claims(csv_path)
    docs = [row_to_document(row) for _, row in df.iterrows()]
    logger.info("Transformed %d records into LLM-ready documents", len(docs))
    return docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    documents = build_documents(Path(__file__).resolve().parents[1] / "data" / "sample_claims.csv")
    for doc in documents[:3]:
        print(f"--- {doc.doc_id} ---\n{doc.text}\n")
