from __future__ import annotations

import logging
import os
import re
import time
from typing import List, Optional

from google import genai

from rag.prompts import DONT_KNOW, build_rag_prompt
from rag.retriever import RetrievalResult


logger = logging.getLogger("hospital_chatbot.rag.gemini_client")


DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def generate_rag_answer(
    *,
    question: str,
    contexts: List[RetrievalResult],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> str:
    """Generate an answer using Gemini, constrained to retrieved context.

    Enforces strict safety rules:
    - No medical diagnosis
    - No treatment advice
    - No doctor ranking
    - If not in context, return “I don’t have that information”

    Notes:
    - This does NOT embed documents using Gemini.
    - This does NOT create any endpoints.
    """

    q = (question or "").strip()
    if not q:
        return DONT_KNOW

    # If we retrieved nothing, we cannot answer from context.
    if not contexts:
        return DONT_KNOW

    # Minimal hard guardrails at the application layer.
    if _looks_like_medical_diagnosis_or_treatment_request(q):
        return (
            "I can help with hospital information (services, branches, policies, FAQs). "
            "For medical advice, diagnosis, or treatment decisions, please consult a licensed clinician."
        )

    if _looks_like_doctor_ranking_request(q):
        return (
            "I can help you find doctors by branch, department, or schedule. "
            "I can’t rank or recommend specific doctors."
        )

    prompt = build_rag_prompt(question=q, contexts=contexts)

    key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "Missing Gemini API key. Set GEMINI_API_KEY (recommended) or GOOGLE_API_KEY."
        )

    client = genai.Client(api_key=key)

    # Use a low temperature because we require strict grounding.
    def _parse_retry_seconds(exc_text: str) -> Optional[float]:
        # Examples we may see:
        # - "Please retry in 8.610127936s."
        # - "'retryDelay': '8s'"
        m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", exc_text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None

        m = re.search(r"retryDelay'\s*:\s*'([0-9]+)s'", exc_text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None

        return None

    # Retry a small number of times on quota/rate-limit errors.
    max_attempts = 3
    last_exc: Optional[Exception] = None
    response = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "temperature": float(temperature),
                },
            )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            is_rate_limited = ("429" in msg) or ("RESOURCE_EXHAUSTED" in msg) or ("rate limit" in msg.lower())
            if not is_rate_limited or attempt >= max_attempts:
                break

            retry_s = _parse_retry_seconds(msg)
            if retry_s is None:
                # Exponential-ish fallback: 1s, 2s, 4s
                retry_s = float(2 ** (attempt - 1))

            # Keep waits bounded so we don't hang requests for too long.
            retry_s = max(0.5, min(retry_s, 10.0))
            logger.warning("Gemini rate-limited (attempt %s/%s). Retrying in %.1fs", attempt, max_attempts, retry_s)
            time.sleep(retry_s)

    if response is None:
        # Preserve existing failure behavior (caller may catch), but surface the last error.
        raise last_exc or RuntimeError("Gemini generation failed")

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        return DONT_KNOW

    # If the model claims knowledge outside the provided context, we can't reliably detect it.
    # We at least enforce the required fallback phrase when it signals uncertainty.
    if _contains_hallucination_signals(text):
        return DONT_KNOW

    return text


def _looks_like_medical_diagnosis_or_treatment_request(question: str) -> bool:
    q = question.lower()
    keywords = [
        "diagnos",
        "symptom",
        "treat",
        "treatment",
        "medicine",
        "medication",
        "dose",
        "dosing",
        "antibiotic",
        "prescribe",
        "cure",
        "should i take",
        "what should i take",
        "home remedy",
    ]
    return any(k in q for k in keywords)


def _looks_like_doctor_ranking_request(question: str) -> bool:
    q = question.lower()
    keywords = [
        "best doctor",
        "top doctor",
        "recommended doctor",
        "recommend a doctor",
        "who is the best",
        "best specialist",
        "top specialist",
    ]
    return any(k in q for k in keywords)


def _contains_hallucination_signals(answer: str) -> bool:
    a = answer.lower().strip()

    # If the model hedges or indicates missing context, force the required fallback.
    signals = [
        "i don't have that information",
        "i do not have that information",
        "not provided in the context",
        "not mentioned in the context",
        "i cannot find",
        "i can't find",
        "i cannot locate",
        "i can't locate",
    ]

    return any(s in a for s in signals)
