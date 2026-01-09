"""Clean and validate normalized doctor data (doctors.json -> doctors_clean.json).

What this does:
- Loads data/doctors.json (output of ingest/scrape_doctors.py)
- Deduplicates doctors by source_doctor_id (merging branches/departments/schedule_days)
- Validates required fields (name, branches, departments)
- Normalizes branch & department names (trim + whitespace collapse + unicode normalize)
- Logs invalid records (and drops them from the cleaned output)
- Writes cleaned output to data/doctors_clean.json

Usage (PowerShell):
  cd "d:/Semester/3-2/Hospital chatbot/hospital-chatbot"
  py -3.13 -m ingest.clean_doctors

Options:
  py -3.13 -m ingest.clean_doctors --in data/doctors.json --out data/doctors_clean.json --log-level INFO
"""

from __future__ import annotations

import argparse
import json
import logging
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field, ValidationError


logger = logging.getLogger("hospital_chatbot.ingest.clean_doctors")


class BranchRef(BaseModel):
    id: int
    name: str


class DepartmentRef(BaseModel):
    id: int
    name: str


class NormalizedDoctor(BaseModel):
    source: str = Field(default="populardiagnostic")
    source_doctor_id: int

    name: str
    degree: Optional[str] = None
    gender: Optional[str] = None

    on_leave: bool = False
    on_future_leave: bool = False
    absent_from: Optional[str] = None
    absent_to: Optional[str] = None

    branches: List[BranchRef] = Field(default_factory=list)
    departments: List[DepartmentRef] = Field(default_factory=list)
    schedule_days: List[str] = Field(default_factory=list)

    fetched_at_utc: Optional[str] = None


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_label(text: str) -> str:
    """Normalize names consistently without changing meaning.

    Rules:
    - Unicode NFKC normalize
    - Strip leading/trailing whitespace
    - Collapse internal whitespace to a single space

    Intentionally does NOT force casing (title/upper) to avoid altering
    acronyms or brand spellings.
    """

    normalized = unicodedata.normalize("NFKC", text)
    normalized = " ".join(normalized.strip().split())
    return normalized


def _dedupe_refs_by_id_keep_first(items: Sequence[Any], kind: str) -> Tuple[List[Any], Dict[int, str]]:
    """Deduplicate BranchRef/DepartmentRef by id, keeping first.

    Returns:
      (deduped_list, canonical_name_by_id)

    `canonical_name_by_id` is used to detect inconsistencies across records.
    """

    seen: Set[int] = set()
    out: List[Any] = []
    canonical_name_by_id: Dict[int, str] = {}

    for item in items:
        if item.id in seen:
            continue
        seen.add(item.id)
        out.append(item)
        canonical_name_by_id[item.id] = item.name

    return out, canonical_name_by_id


def _merge_doctors(a: NormalizedDoctor, b: NormalizedDoctor) -> NormalizedDoctor:
    """Merge two records for the same doctor id, unioning list fields."""

    def merge_branches(xs: List[BranchRef], ys: List[BranchRef]) -> List[BranchRef]:
        by_id: Dict[int, BranchRef] = {x.id: x for x in xs}
        for y in ys:
            by_id.setdefault(y.id, y)
        seen: Set[int] = set()
        out: List[BranchRef] = []
        for item in xs + ys:
            if item.id in seen:
                continue
            seen.add(item.id)
            out.append(by_id[item.id])
        return out

    def merge_departments(xs: List[DepartmentRef], ys: List[DepartmentRef]) -> List[DepartmentRef]:
        by_id: Dict[int, DepartmentRef] = {x.id: x for x in xs}
        for y in ys:
            by_id.setdefault(y.id, y)
        seen: Set[int] = set()
        out: List[DepartmentRef] = []
        for item in xs + ys:
            if item.id in seen:
                continue
            seen.add(item.id)
            out.append(by_id[item.id])
        return out

    def merge_days(xs: List[str], ys: List[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for day in xs + ys:
            day_norm = _normalize_label(day)
            key = day_norm.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(day_norm)
        return out

    def pick_str(preferred: Optional[str], fallback: Optional[str]) -> Optional[str]:
        if preferred is not None and preferred.strip():
            return preferred
        if fallback is not None and fallback.strip():
            return fallback
        return None

    return NormalizedDoctor(
        source=a.source,
        source_doctor_id=a.source_doctor_id,
        name=_normalize_label(pick_str(b.name, a.name) or ""),
        degree=pick_str(b.degree, a.degree),
        gender=pick_str(b.gender, a.gender),
        on_leave=a.on_leave or b.on_leave,
        on_future_leave=a.on_future_leave or b.on_future_leave,
        absent_from=pick_str(b.absent_from, a.absent_from),
        absent_to=pick_str(b.absent_to, a.absent_to),
        branches=merge_branches(a.branches, b.branches),
        departments=merge_departments(a.departments, b.departments),
        schedule_days=merge_days(a.schedule_days, b.schedule_days),
        fetched_at_utc=pick_str(b.fetched_at_utc, a.fetched_at_utc),
    )


def _parse_input_doctors(payload: Any) -> List[Dict[str, Any]]:
    """Support either:

    - { ..., "doctors": [ {doctor}, ... ] }
    - [ {doctor}, ... ]
    """

    if isinstance(payload, dict):
        doctors = payload.get("doctors")
        if isinstance(doctors, list):
            return [d for d in doctors if isinstance(d, dict)]
        return []

    if isinstance(payload, list):
        return [d for d in payload if isinstance(d, dict)]

    return []


def _normalize_refs(
    refs: Sequence[Any],
    *,
    kind: str,
    canonical_name_by_id: Dict[int, str],
    doctor_id: int,
    mismatch_stats: Dict[str, int],
    mismatch_log_limit: int,
) -> List[Any]:
    normalized: List[Any] = []
    for ref in refs:
        new_name = _normalize_label(ref.name)
        if ref.id in canonical_name_by_id and canonical_name_by_id[ref.id] != new_name:
            mismatch_stats[kind] = mismatch_stats.get(kind, 0) + 1
            if mismatch_stats[kind] <= mismatch_log_limit:
                logger.warning(
                    "%s name mismatch for id=%s (doctor_id=%s): '%s' vs '%s' (keeping '%s')",
                    kind,
                    ref.id,
                    doctor_id,
                    canonical_name_by_id[ref.id],
                    new_name,
                    canonical_name_by_id[ref.id],
                )
            # keep canonical
            normalized.append(ref.__class__(id=ref.id, name=canonical_name_by_id[ref.id]))
        else:
            canonical_name_by_id.setdefault(ref.id, new_name)
            normalized.append(ref.__class__(id=ref.id, name=new_name))

    deduped, _ = _dedupe_refs_by_id_keep_first(normalized, kind=kind)
    return deduped


def clean_doctors(
    raw_doctors: Sequence[Dict[str, Any]],
    *,
    max_invalid_logs: int,
    mismatch_log_limit: int,
) -> Tuple[List[NormalizedDoctor], int]:
    """Parse, dedupe, normalize names, and validate required fields.

    Returns:
      (cleaned_doctors, invalid_count)
    """

    parsed: List[NormalizedDoctor] = []
    invalid_count = 0
    invalid_logged = 0

    for idx, raw in enumerate(raw_doctors):
        try:
            doc = NormalizedDoctor.model_validate(raw)
        except ValidationError as exc:
            invalid_count += 1
            if invalid_logged < max_invalid_logs:
                logger.warning("Invalid record (validation) idx=%s: %s", idx, exc)
                invalid_logged += 1
            continue

        # basic scalar normalization
        doc.name = _normalize_label(doc.name)
        if doc.degree is not None:
            doc.degree = _normalize_label(doc.degree)
        if doc.gender is not None:
            doc.gender = _normalize_label(doc.gender)

        parsed.append(doc)

    # Deduplicate by id (merge)
    by_id: Dict[int, NormalizedDoctor] = {}
    for doc in parsed:
        existing = by_id.get(doc.source_doctor_id)
        by_id[doc.source_doctor_id] = doc if existing is None else _merge_doctors(existing, doc)

    # Normalize branch/department names consistently across entire dataset
    canonical_branch_name_by_id: Dict[int, str] = {}
    canonical_dept_name_by_id: Dict[int, str] = {}
    mismatch_stats: Dict[str, int] = {}

    cleaned: List[NormalizedDoctor] = []
    for doc in sorted(by_id.values(), key=lambda d: d.source_doctor_id):
        doc.branches = _normalize_refs(
            doc.branches,
            kind="Branch",
            canonical_name_by_id=canonical_branch_name_by_id,
            doctor_id=doc.source_doctor_id,
            mismatch_stats=mismatch_stats,
            mismatch_log_limit=mismatch_log_limit,
        )
        doc.departments = _normalize_refs(
            doc.departments,
            kind="Department",
            canonical_name_by_id=canonical_dept_name_by_id,
            doctor_id=doc.source_doctor_id,
            mismatch_stats=mismatch_stats,
            mismatch_log_limit=mismatch_log_limit,
        )

        # Required-field validation (post-merge)
        missing: List[str] = []
        if not doc.name.strip():
            missing.append("name")
        if not doc.branches:
            missing.append("branches")
        if not doc.departments:
            missing.append("departments")

        if missing:
            invalid_count += 1
            if invalid_logged < max_invalid_logs:
                logger.warning(
                    "Dropping doctor_id=%s due to missing required fields: %s",
                    doc.source_doctor_id,
                    ", ".join(missing),
                )
                invalid_logged += 1
            continue

        cleaned.append(doc)

    if mismatch_stats:
        # Note: these are name inconsistencies across the dataset for the same id.
        logger.info(
            "Name mismatches detected (same id, different names): %s",
            ", ".join(f"{k}={v}" for k, v in sorted(mismatch_stats.items())),
        )

    return cleaned, invalid_count


def write_clean_json(
    doctors: Sequence[NormalizedDoctor],
    *,
    input_path: Path,
    output_path: Path,
    invalid_count: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "source": "populardiagnostic",
        "input": input_path.as_posix(),
        "generated_at_utc": _now_utc_iso(),
        "count": len(doctors),
        "dropped_invalid_count": invalid_count,
        "doctors": [d.model_dump(mode="json") for d in doctors],
    }

    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean and validate doctors.json")
    parser.add_argument(
        "--in",
        dest="input_path",
        type=str,
        default=str(Path("data") / "doctors.json"),
        help="Input JSON path (default: data/doctors.json)",
    )
    parser.add_argument(
        "--out",
        dest="output_path",
        type=str,
        default=str(Path("data") / "doctors_clean.json"),
        help="Output JSON path (default: data/doctors_clean.json)",
    )
    parser.add_argument(
        "--max-invalid-logs",
        type=int,
        default=50,
        help="Max invalid records to log individually (default: 50)",
    )
    parser.add_argument(
        "--mismatch-log-limit",
        type=int,
        default=20,
        help="Max branch/department name mismatches to log (default: 20)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)

    if not input_path.exists():
        logger.error("Input file not found: %s", input_path.as_posix())
        return 2

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.exception("Failed to read/parse JSON: %s", exc)
        return 1

    raw_doctors = _parse_input_doctors(payload)
    if not raw_doctors:
        logger.error("No doctors found in input JSON: %s", input_path.as_posix())
        return 1

    cleaned, invalid_count = clean_doctors(
        raw_doctors,
        max_invalid_logs=args.max_invalid_logs,
        mismatch_log_limit=args.mismatch_log_limit,
    )

    write_clean_json(
        cleaned,
        input_path=input_path,
        output_path=output_path,
        invalid_count=invalid_count,
    )

    logger.info(
        "Cleaned doctors written to %s (kept=%s dropped_invalid=%s)",
        output_path.as_posix(),
        len(cleaned),
        invalid_count,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
