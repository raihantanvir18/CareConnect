from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class DoctorQuery:
    branch: Optional[str] = None
    department: Optional[str] = None
    day: Optional[str] = None


def detect_intent(message: str) -> str:
    """Return 'doctor_search' or 'hospital_info'.

    This is intentionally simple and conservative.
    """

    text = (message or "").strip().lower()
    if not text:
        return "hospital_info"

    # Doctor intent should be triggered by explicit doctor-seeking terms.
    doctor_keywords = [
        "doctor",
        "dr.",
        " dr ",
        "specialist",
        "physician",
        "appointment",
        "chamber",
        "schedule",
    ]

    hospital_info_keywords = [
        "service",
        "services",
        "about",
        "faq",
        "policy",
        "policies",
        "branch",
        "branches",
        "department",
        "departments",
        "address",
        "location",
        "hours",
        "timing",
        "contact",
        "phone",
    ]

    # Prefer hospital-info if it's clearly requested (e.g., services/FAQs/policies).
    if any(k in text for k in hospital_info_keywords):
        # But if the user explicitly mentions doctor search, route to structured search.
        if any(k in text for k in doctor_keywords):
            return "doctor_search"
        return "hospital_info"

    if any(k in text for k in doctor_keywords):
        return "doctor_search"

    # Default to hospital info.
    return "hospital_info"


def extract_doctor_filters(
    message: str,
    *,
    known_branches: Sequence[str],
    known_departments: Sequence[str],
    known_days: Sequence[str],
) -> DoctorQuery:
    """Best-effort extraction of branch/department/day by exact name mention."""

    text = (message or "").lower()

    branch = _find_best_match(text, known_branches)
    department = _find_best_match(text, known_departments)
    day = _find_best_match(text, known_days)

    return DoctorQuery(branch=branch, department=department, day=day)


def _find_best_match(text: str, candidates: Sequence[str]) -> Optional[str]:
    # Prefer the longest match to reduce ambiguity.
    best: Optional[str] = None
    best_len = 0
    for c in candidates:
        c_norm = c.strip().lower()
        if not c_norm:
            continue
        if _contains_phrase(text, c_norm):
            if len(c_norm) > best_len:
                best = c
                best_len = len(c_norm)
    return best


def _contains_phrase(text: str, phrase: str) -> bool:
    # word-boundary-ish match for phrase
    pattern = r"\b" + re.escape(phrase) + r"\b"
    return re.search(pattern, text) is not None
