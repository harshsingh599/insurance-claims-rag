"""Optional LLM generation layer.

If an ANTHROPIC_API_KEY is set in the environment, the API can use Claude to
synthesise a natural-language answer grounded in the retrieved claims context.
Without a key, the system falls back to the extractive answer produced by the
RAG pipeline, so the project runs fully offline.
"""

from __future__ import annotations

import os

SYSTEM_PROMPT = (
    "You are an insurance claims analyst assistant. Answer the user's question "
    "using ONLY the claims context provided. Cite claim IDs (e.g. CLM-10001) for "
    "every factual statement. If the context does not contain the answer, say so "
    "clearly rather than guessing."
)


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def generate_with_llm(query: str, context: str, model: str = "claude-3-5-haiku-latest") -> str:
    """Generate a grounded answer with Claude. Raises if the SDK/key is missing."""
    import anthropic  # imported lazily so the dependency stays optional

    client = anthropic.Anthropic()
    message = client.messages.create(
        model=model,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Claims context:\n\n{context}\n\nQuestion: {query}",
            }
        ],
    )
    return "".join(block.text for block in message.content if block.type == "text")
