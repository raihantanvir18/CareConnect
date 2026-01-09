from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from rapidfuzz import fuzz, process

from utils.fuzzy import normalize_for_match


ResolutionStatus = Literal["resolved", "ambiguous", "discarded"]


@dataclass(frozen=True)
class EntityResolution:
    status: ResolutionStatus
    value: Optional[str] = None
    options: Optional[List[str]] = None


def build_norm_map(values: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    """Build a deterministic {normalized -> canonical} mapping and its key list.

    If multiple canonicals normalize to the same key, the first (sorted input) wins.
    """

    norm_to_canonical: Dict[str, str] = {}
    for v in values:
        nv = normalize_for_match(v)
        if not nv:
            continue
        norm_to_canonical.setdefault(nv, v)

    keys = list(norm_to_canonical.keys())
    keys.sort()
    return norm_to_canonical, keys


def resolve_entity(
    raw_value: Optional[str],
    *,
    norm_to_canonical: Dict[str, str],
    norm_choices: Sequence[str],
    score_cutoff: int = 85,
) -> EntityResolution:
    """Resolve a possibly misspelled entity against a known set.

    Deterministic rules:
    - exact normalized match => resolved
    - fuzzy WRatio with score_cutoff=85
      - exactly one match with score >= 90 => resolved
      - any matches in 85..89 => ambiguous (ask user)
      - no matches >= 85 => discarded
    """

    if not raw_value or not str(raw_value).strip():
        return EntityResolution(status="resolved", value=None, options=None)

    norm = normalize_for_match(str(raw_value))
    if not norm:
        return EntityResolution(status="discarded", value=None, options=None)

    # Exact normalized match
    if norm in norm_to_canonical:
        return EntityResolution(status="resolved", value=norm_to_canonical[norm], options=None)

    results = process.extract(
        norm,
        norm_choices,
        scorer=fuzz.WRatio,
        score_cutoff=score_cutoff,
        limit=5,
    )

    if not results:
        return EntityResolution(status="discarded", value=None, options=None)

    high = [r for r in results if float(r[1]) >= 90.0]
    if len(high) == 1:
        choice_norm = high[0][0]
        canonical = norm_to_canonical.get(choice_norm)
        if canonical:
            return EntityResolution(status="resolved", value=canonical, options=None)
        return EntityResolution(status="discarded", value=None, options=None)

    # Any matches in 85..89 are treated as ambiguous (do not guess)
    ambiguous = [r for r in results if 85.0 <= float(r[1]) < 90.0]
    if ambiguous or len(high) > 1:
        option_norms = [r[0] for r in (high + ambiguous)]
        options = [norm_to_canonical[n] for n in option_norms if n in norm_to_canonical]
        # Deduplicate deterministically
        options = sorted(dict.fromkeys(options))
        return EntityResolution(status="ambiguous", value=None, options=options)

    return EntityResolution(status="discarded", value=None, options=None)
