"""RAG pipeline: Sentence-Transformers (MiniLM) embeddings + FAISS
cosine-similarity search over LLM-ready claims documents.

Cosine similarity is implemented with a FAISS inner-product index
(IndexFlatIP) over L2-normalised embeddings, which is mathematically
equivalent to cosine similarity.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.etl import ClaimDocument, build_documents

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR = Path(__file__).resolve().parents[1] / "index"
INDEX_FILE = INDEX_DIR / "claims.faiss"
DOCS_FILE = INDEX_DIR / "documents.pkl"

# Context-window control for the generation step: cap total retrieved context.
MAX_CONTEXT_CHARS = 6000


class ClaimsRAGPipeline:
    """End-to-end retrieval pipeline over insurance claims documents."""

    def __init__(self, model_name: str = MODEL_NAME):
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.index: faiss.Index | None = None
        self.documents: list[ClaimDocument] = []

    # ------------------------------------------------------------------ #
    # Index construction
    # ------------------------------------------------------------------ #
    def build_index(self, csv_path: str | Path) -> None:
        """Embed all claims documents and build a cosine-similarity index."""
        self.documents = build_documents(csv_path)
        texts = [doc.text for doc in self.documents]

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,  # unit vectors -> inner product == cosine
            show_progress_bar=False,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        logger.info("Built FAISS index with %d vectors (dim=%d)", self.index.ntotal, dim)

    def save(self, index_dir: Path = INDEX_DIR) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "claims.faiss"))
        with open(index_dir / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        logger.info("Persisted index and documents to %s", index_dir)

    def load(self, index_dir: Path = INDEX_DIR) -> None:
        self.index = faiss.read_index(str(index_dir / "claims.faiss"))
        with open(index_dir / "documents.pkl", "rb") as f:
            self.documents = pickle.load(f)
        logger.info("Loaded index with %d vectors", self.index.ntotal)

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """Return the top-k most semantically similar claims documents."""
        if self.index is None:
            raise RuntimeError("Index not built or loaded. Call build_index() or load().")

        query_vec = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = self.documents[int(idx)]
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "score": round(float(score), 4),
                    "text": doc.text,
                    "metadata": doc.metadata,
                }
            )
        return results

    def build_context(self, results: list[dict]) -> str:
        """Assemble retrieved documents into a context block, enforcing the
        context-window character budget."""
        parts: list[str] = []
        used = 0
        for r in results:
            chunk = f"[{r['doc_id']}] {r['text']}"
            if used + len(chunk) > MAX_CONTEXT_CHARS:
                break
            parts.append(chunk)
            used += len(chunk)
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ #
    # Answer composition (extractive; optionally swap in an LLM)
    # ------------------------------------------------------------------ #
    def answer(self, query: str, top_k: int = 4) -> dict:
        """Retrieve relevant claims and compose a grounded answer.

        By default this returns an extractive answer built from the retrieved
        documents. To use a hosted LLM for generation, see `generate_with_llm`
        in src/llm.py and pass the assembled context as grounding.
        """
        results = self.retrieve(query, top_k=top_k)
        context = self.build_context(results)

        if not results:
            summary = "No relevant claims were found for this query."
        else:
            top = results[0]
            summary = (
                f"Most relevant claim: {top['doc_id']} "
                f"({top['metadata']['claim_type']}, status: {top['metadata']['claim_status']}, "
                f"similarity {top['score']:.2f}). "
                f"{len(results)} matching claim(s) retrieved in total."
            )

        return {
            "query": query,
            "summary": summary,
            "context": context,
            "results": results,
        }


def get_or_build_pipeline(csv_path: str | Path) -> ClaimsRAGPipeline:
    """Load a persisted index if present, otherwise build it from the CSV."""
    pipeline = ClaimsRAGPipeline()
    if INDEX_FILE.exists() and DOCS_FILE.exists():
        pipeline.load()
    else:
        pipeline.build_index(csv_path)
        pipeline.save()
    return pipeline
