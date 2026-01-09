from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rapidfuzz import fuzz, process


BENGALI_RANGE = "\u0980-\u09FF"


@dataclass(frozen=True)
class FuzzyMatch:
    source_doctor_id: int
    name: str
    score: float


_PREFIX_RE = re.compile(
    r"^(?:\s*(?:dr\.?|prof\.?|professor|md\.?|m\.?d\.?|ডা\.?|ডাঃ|ডাক্তার)\s+)+",
    flags=re.IGNORECASE,
)

# Keep letters/digits/underscore, whitespace, and Bengali letters.
# Everything else becomes a space (punctuation removal).
_PUNCT_RE = re.compile(rf"[^0-9A-Za-z_\s{BENGALI_RANGE}]+")
_WS_RE = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """Unicode-safe normalization for Bengali + English.

    - NFKC normalize
    - lowercase
    - strip common name prefixes (Dr/Prof/Md/ডা)
    - remove punctuation
    - collapse whitespace
    """

    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("\u00a0", " ")
    t = t.strip().lower()
    t = _PREFIX_RE.sub("", t)
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def looks_like_name_candidate(candidate: str) -> bool:
    cand = normalize_for_match(candidate)
    if len(cand) < 3:
        return False

    # must contain at least one letter (Latin or Bengali)
    has_letter = bool(re.search(rf"[A-Za-z{BENGALI_RANGE}]", cand))
    if not has_letter:
        return False

    # avoid generic phrases
    generic = {
        "doctor",
        "doctors",
        "specialist",
        "specialists",
        "physician",
        "appointment",
        "schedule",
        "available",
        "list",
        "branch",
        "branches",
        "department",
        "departments",
        "service",
        "services",
        "faq",
        "faqs",
        "ডাক্তার",
        "ডা",
        "ডাঃ",
        "তালিকা",
        "ব্রাঞ্চ",
        "শাখা",
        "বিভাগ",
        "ডিপার্টমেন্ট",
    }
    if cand in generic:
        return False

    return True


def extract_name_candidate(
    message: str,
    *,
    known_branches: Sequence[str],
    known_departments: Sequence[str],
    known_days: Sequence[str],
) -> Optional[str]:
    """Extract a possible doctor-name phrase from a mixed query.

    Approach:
    - normalize message
    - remove any exact mentions of known branch/department/day (normalized)
    - remove common non-name keywords
    - whatever remains (if name-like) is treated as a name candidate

    This is heuristic and MUST be assistive only.
    """

    text = normalize_for_match(message)
    if not text:
        return None

    # Remove known constraints from text (exact phrase removal in normalized space).
    for item in list(known_branches) + list(known_departments) + list(known_days):
        it = normalize_for_match(item)
        if it:
            text = re.sub(rf"\b{re.escape(it)}\b", " ", text)

    # Remove common keywords that are not part of names.
    noise_phrases = [
        "doctor",
        "doctors",
        "specialist",
        "specialists",
        "physician",
        "appointment",
        "chamber",
        "schedule",
        "available",
        "list",
        "branch",
        "branches",
        "department",
        "departments",
        "in",
        "at",
        "of",
        "give",
        "me",
        "show",
        "find",
        "ডাক্তার",
        "ডা",
        "ডাঃ",
        "তালিকা",
        "দেখান",
        "খুঁজে",
    ]
    for w in noise_phrases:
        ww = normalize_for_match(w)
        if ww:
            text = re.sub(rf"\b{re.escape(ww)}\b", " ", text)

    text = _WS_RE.sub(" ", text).strip()
    if not looks_like_name_candidate(text):
        return None

    return text


def match_doctor_names(
    name_candidate: str,
    *,
    doctor_id_to_name: Dict[int, str],
    score_cutoff: int = 80,
    limit: int = 10,
) -> List[FuzzyMatch]:
    """Fuzzy match a name against a {id -> name} mapping.

    Uses RapidFuzz WRatio on normalized strings.
    Returns matches with score >= score_cutoff.
    """

    query = normalize_for_match(name_candidate)
    if not looks_like_name_candidate(query):
        return []

    # Normalize all options once.
    normalized_options = {doc_id: normalize_for_match(name) for doc_id, name in doctor_id_to_name.items()}

    results = process.extract(
        query,
        normalized_options,
        scorer=fuzz.WRatio,
        score_cutoff=score_cutoff,
        limit=limit,
    )

    out: List[FuzzyMatch] = []
    # For dict choices, RapidFuzz returns tuples: (choice_value, score, choice_key)
    for _choice, score, doc_id in results:
        try:
            doc_id_int = int(doc_id)
        except (TypeError, ValueError):
            continue

        original_name = doctor_id_to_name.get(doc_id_int)
        if not original_name:
            continue
        out.append(FuzzyMatch(source_doctor_id=doc_id_int, name=original_name, score=float(score)))

    # Sort by score desc, then id asc (deterministic)
    out.sort(key=lambda m: (-m.score, m.source_doctor_id))
    return out
