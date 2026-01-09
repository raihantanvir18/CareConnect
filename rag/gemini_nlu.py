from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from google import genai

from utils.fuzzy import normalize_for_match


NLUIntent = Literal["doctor_search", "hospital_info"]


@dataclass(frozen=True)
class NLUResult:
    intent: NLUIntent
    doctor_name: Optional[str] = None
    branch: Optional[str] = None
    department: Optional[str] = None
    day: Optional[str] = None


DEFAULT_NLU_MODEL = os.getenv("GEMINI_NLU_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None

    t = text.strip()
    # Strip ```json ... ``` fences if present
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"\s*```$", "", t).strip()

    # Fast path: whole string is JSON
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # Fallback: try to find the first JSON object in the text
    m = re.search(r"\{[\s\S]*\}", t)
    if not m:
        return None

    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _pick_known(value: Optional[str], known: Sequence[str]) -> Optional[str]:
    """Return the matching known item by normalized equality (no fuzzy here)."""

    if not value:
        return None

    v = normalize_for_match(value)
    if not v:
        return None

    for item in known:
        if normalize_for_match(item) == v:
            return item

    return None


def _clean_doctor_name(
    doctor_name: Optional[str],
    *,
    branch: Optional[str],
    department: Optional[str],
    day: Optional[str],
) -> Optional[str]:
    if not doctor_name:
        return None

    dn = doctor_name.strip()
    if not dn:
        return None

    norm = normalize_for_match(dn)
    if not norm:
        return None

    # Reject common connector/keyword outputs from the model.
    bad = {
        "and",
        "or",
        "of",
        "the",
        "a",
        "an",
        "list",
        "doctors",
        "doctor",
        "branch",
        "department",
        "details",
    }
    if norm in bad:
        return None

    # If it exactly equals an extracted structured value, it's not a person name.
    if branch and norm == normalize_for_match(branch):
        return None
    if department and norm == normalize_for_match(department):
        return None
    if day and norm == normalize_for_match(day):
        return None

    # Require at least one alphabetic token of length >= 2.
    tokens = [t for t in norm.split() if t]
    alpha_tokens = [t for t in tokens if len(t) >= 2 and t.isalpha()]
    if not alpha_tokens:
        return None

    return dn


def gemini_classify_and_extract(
    *,
    message: str,
    known_branches: Sequence[str],
    known_departments: Sequence[str],
    known_days: Sequence[str],
    api_key: Optional[str] = None,
    model: str = DEFAULT_NLU_MODEL,
) -> Optional[NLUResult]:
    """Use Gemini for intent classification + slot extraction (JSON only).

    Safety / architecture:
    - This function must NOT receive or send doctor DB/schedules.
    - It only uses the user message plus simple instructions.
    - Output is treated as untrusted; we validate branch/department/day against known lists.

    Returns None if key missing or model output is not parseable.
    """

    q = (message or "").strip()
    if not q:
        return None

    key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        return None

    prompt = (
        "You are a JSON-only intent classifier for a hospital chatbot.\n"
        "Decide if the user is asking to FIND A DOCTOR (doctor_search) or asking HOSPITAL INFORMATION (hospital_info).\n"
        "If doctor_search, extract any explicitly mentioned fields:\n"
        "- doctor_name (ONLY a PERSON name; remove titles like Dr/Prof/ডা)\n"
        "- branch\n"
        "- department\n"
        "- day (Saturday..Friday)\n\n"
        "Rules:\n"
        "- Output MUST be a single JSON object and nothing else.\n"
        "- Do not guess. If unknown/not stated, use null.\n"
        "- doctor_name must NOT be a connector/keyword (e.g., 'and', 'of', 'branch', 'department', 'list', 'doctors'). If unsure, set null.\n"
        "- If the message is asking for a list by branch/department and no person is named, set doctor_name=null.\n"
        "- Keep values short, plain strings.\n\n"
        "Return this schema exactly:\n"
        "{\"intent\": \"doctor_search\"|\"hospital_info\", \"doctor_name\": string|null, \"branch\": string|null, \"department\": string|null, \"day\": string|null}\n\n"
        f"USER_MESSAGE: {q}"
    )

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "temperature": 0.0,
        },
    )

    raw = (getattr(response, "text", None) or "").strip()
    data = _extract_json(raw)
    if not data:
        return None

    intent = data.get("intent")
    if intent not in {"doctor_search", "hospital_info"}:
        return None

    doctor_name = data.get("doctor_name")
    if isinstance(doctor_name, str):
        doctor_name = doctor_name.strip() or None
    else:
        doctor_name = None

    branch = data.get("branch") if isinstance(data.get("branch"), str) else None
    department = data.get("department") if isinstance(data.get("department"), str) else None
    day = data.get("day") if isinstance(data.get("day"), str) else None

    # NOTE: Branch/department are intentionally returned as raw strings so the API
    # layer can apply deterministic, auditable correction (RapidFuzz) after extraction.
    # Day is kept strict because it's a small closed set.
    day = _pick_known(day, known_days)

    doctor_name = _clean_doctor_name(
        doctor_name,
        branch=branch,
        department=department,
        day=day,
    )

    return NLUResult(
        intent=intent,
        doctor_name=doctor_name,
        branch=branch,
        department=department,
        day=day,
    )
