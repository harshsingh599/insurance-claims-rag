"""FastAPI REST microservice exposing the claims RAG pipeline.

Design notes
------------
* Stateless request handling: no per-user session state is held; every request
  carries everything needed to answer it. The only shared state is the
  read-only FAISS index + embedding model, loaded once at startup.
* Low-latency inference: the embedding model and index are initialised in the
  lifespan handler (cold-start cost paid once), and retrieval is a single
  vectorised FAISS search per request.

Run with:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.llm import generate_with_llm, llm_available
from src.rag_pipeline import ClaimsRAGPipeline, get_or_build_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_claims.csv"

_pipeline: ClaimsRAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding model and FAISS index once at startup."""
    global _pipeline
    logger.info("Initialising RAG pipeline...")
    _pipeline = get_or_build_pipeline(DATA_PATH)
    logger.info("RAG pipeline ready (%d documents indexed)", len(_pipeline.documents))
    yield
    _pipeline = None


app = FastAPI(
    title="Insurance Claims RAG API",
    description="Semantic query service over structured insurance claims data "
    "using MiniLM embeddings and FAISS cosine-similarity search.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------- #
# Schemas
# ---------------------------------------------------------------------- #
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, examples=["Which auto claims were rejected and why?"])
    top_k: int = Field(4, ge=1, le=10, description="Number of documents to retrieve")
    use_llm: bool = Field(False, description="Generate a natural-language answer with an LLM if available")


class RetrievedDoc(BaseModel):
    doc_id: str
    score: float
    text: str
    metadata: dict


class QueryResponse(BaseModel):
    query: str
    answer: str
    results: list[RetrievedDoc]
    latency_ms: float
    llm_used: bool


# ---------------------------------------------------------------------- #
# Endpoints
# ---------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict:
    """Liveness/readiness probe."""
    ready = _pipeline is not None and _pipeline.index is not None
    return {"status": "ok" if ready else "initialising", "documents_indexed": len(_pipeline.documents) if _pipeline else 0}


@app.post("/query", response_model=QueryResponse)
def query_claims(request: QueryRequest) -> QueryResponse:
    """Semantic query over the claims corpus. Stateless: each call is self-contained."""
    if _pipeline is None or _pipeline.index is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    start = time.perf_counter()
    result = _pipeline.answer(request.query, top_k=request.top_k)

    answer = result["summary"]
    llm_used = False
    if request.use_llm and llm_available():
        try:
            answer = generate_with_llm(request.query, result["context"])
            llm_used = True
        except Exception as exc:  # graceful degradation to extractive answer
            logger.warning("LLM generation failed, falling back to extractive answer: %s", exc)

    latency_ms = (time.perf_counter() - start) * 1000

    return QueryResponse(
        query=request.query,
        answer=answer,
        results=[RetrievedDoc(**r) for r in result["results"]],
        latency_ms=round(latency_ms, 2),
        llm_used=llm_used,
    )


@app.get("/claims/{claim_id}")
def get_claim(claim_id: str) -> dict:
    """Direct lookup of a single claim document by ID."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")
    for doc in _pipeline.documents:
        if doc.doc_id.lower() == claim_id.lower():
            return {"doc_id": doc.doc_id, "text": doc.text, "metadata": doc.metadata}
    raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")
