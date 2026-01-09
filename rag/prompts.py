from __future__ import annotations

from typing import Iterable, List

from rag.retriever import RetrievalResult


DONT_KNOW = "I don’t have that information."


def build_rag_prompt(*, question: str, contexts: List[RetrievalResult]) -> str:
    """Build a strict, context-only prompt.

    Safety rules:
    - Non-clinical assistant only
    - No diagnosis, no treatment advice
    - No doctor ranking
    - Answer ONLY from provided context
    - If missing from context, reply exactly: I don’t have that information
    """

    context_block = _format_context(contexts)

    return (
        "You are a non-clinical hospital information assistant for a diagnostic center website.\n"
        "You must follow these rules strictly:\n"
        "1) Do NOT provide medical diagnosis.\n"
        "2) Do NOT give treatment advice, medication advice, or dosing guidance.\n"
        "3) Do NOT rank or recommend doctors.\n"
        "4) Answer ONLY using the provided CONTEXT. Do NOT use outside knowledge.\n"
        f"5) If the answer is not clearly stated in the CONTEXT, reply exactly: {DONT_KNOW}\n"
        "\n"
        "CONTEXT:\n"
        f"{context_block}\n"
        "\n"
        "USER QUESTION:\n"
        f"{question.strip()}\n"
        "\n"
        "INSTRUCTIONS FOR YOUR RESPONSE:\n"
        "- Be concise and neutral.\n"
        "- If asked for medical advice, refuse and suggest consulting a licensed clinician.\n"
        f"- If not in context, output exactly: {DONT_KNOW}\n"
    )


def _format_context(contexts: List[RetrievalResult]) -> str:
    if not contexts:
        return "(no relevant context retrieved)"

    lines: List[str] = []
    for i, item in enumerate(contexts, start=1):
        md = item.metadata
        header = f"[#{i}] category={md.category} source={md.source} chunk={md.chunk_index} score={item.score:.4f}"
        lines.append(header)
        lines.append(item.text)
        lines.append("")

    return "\n".join(lines).strip()
