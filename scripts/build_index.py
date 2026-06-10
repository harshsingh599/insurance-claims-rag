"""One-off script to (re)build the FAISS index from the claims CSV.

Usage:
    python scripts/build_index.py [path/to/claims.csv]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag_pipeline import ClaimsRAGPipeline  # noqa: E402

logging.basicConfig(level=logging.INFO)

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_claims.csv"


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    pipeline = ClaimsRAGPipeline()
    pipeline.build_index(csv_path)
    pipeline.save()
    print(f"Index built from {csv_path} with {pipeline.index.ntotal} documents.")


if __name__ == "__main__":
    main()
