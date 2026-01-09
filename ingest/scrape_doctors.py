"""Doctor data extractor (API -> normalized JSON).

Usage (PowerShell):
    cd "d:/Semester/3-2/Hospital chatbot/hospital-chatbot"

  # Option A: pass token explicitly
  python -m ingest.scrape_doctors --token "<PUBLIC_SESSION_TOKEN>"

  # Option B: use env var
  $env:POPULAR_DIAGNOSTIC_TOKEN = "<PUBLIC_SESSION_TOKEN>"
  python -m ingest.scrape_doctors

Optional:
  # Fetch only certain branches (repeatable)
  python -m ingest.scrape_doctors --branch 1 --branch 2

Output:
  Writes normalized doctors to data/doctors.json

Notes:
  - This extractor is intentionally non-clinical; it only collects publicly available
    doctor directory data for search.
  - Some API fields can be null; normalization handles this safely.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import httpx
from pydantic import BaseModel, Field, ValidationError


API_URL = "https://api.populardiagnostic.com/api/doctors"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_PAGES = 10_000
DEFAULT_PAGE_START = 1
DEFAULT_SLEEP_SECONDS = 0.1


logger = logging.getLogger("hospital_chatbot.ingest.scrape_doctors")


class BranchRef(BaseModel):
    id: int
    name: str


class DepartmentRef(BaseModel):
    id: int
    name: str


class NormalizedDoctor(BaseModel):
    """Agreed schema for structured doctor storage (NOT RAG).

    This schema is designed for stable filtering (branch/department/availability)
    and for safe display.
    """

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

    # Schedule days are extracted but should NOT be used for LLM/RAG.
    # This remains structured for future availability filters.
    schedule_days: List[str] = Field(default_factory=list)

    fetched_at_utc: str


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        return v or None
    return str(value)


def _normalize_branch_list(raw_doctor: Dict[str, Any]) -> List[BranchRef]:
    out: List[BranchRef] = []
    raw_branches = raw_doctor.get("branches") or []
    if not isinstance(raw_branches, list):
        return out

    for item in raw_branches:
        if not isinstance(item, dict):
            continue
        branch = item.get("branch")
        if not isinstance(branch, dict):
            continue
        branch_id = branch.get("id")
        branch_name = branch.get("name")
        if isinstance(branch_id, int) and isinstance(branch_name, str) and branch_name.strip():
            out.append(BranchRef(id=branch_id, name=branch_name.strip()))

    # de-dup while preserving order
    seen: Set[int] = set()
    deduped: List[BranchRef] = []
    for b in out:
        if b.id in seen:
            continue
        seen.add(b.id)
        deduped.append(b)
    return deduped


def _normalize_department_list(raw_doctor: Dict[str, Any]) -> List[DepartmentRef]:
    out: List[DepartmentRef] = []
    raw_specialists = raw_doctor.get("specialists") or []
    if not isinstance(raw_specialists, list):
        return out

    for item in raw_specialists:
        if not isinstance(item, dict):
            continue
        specialist = item.get("specialist")
        if not isinstance(specialist, dict):
            continue
        dept_id = specialist.get("id")
        dept_name = specialist.get("name")
        if isinstance(dept_id, int) and isinstance(dept_name, str) and dept_name.strip():
            out.append(DepartmentRef(id=dept_id, name=dept_name.strip()))

    seen: Set[int] = set()
    deduped: List[DepartmentRef] = []
    for d in out:
        if d.id in seen:
            continue
        seen.add(d.id)
        deduped.append(d)
    return deduped


def _normalize_schedule_days(raw_doctor: Dict[str, Any]) -> List[str]:
    raw_schedule = raw_doctor.get("schedule") or []
    if not isinstance(raw_schedule, list):
        return []

    days: List[str] = []
    for item in raw_schedule:
        if not isinstance(item, dict):
            continue
        day = item.get("day")
        if isinstance(day, str) and day.strip():
            days.append(day.strip())

    # de-dup preserving order
    seen: Set[str] = set()
    deduped: List[str] = []
    for d in days:
        key = d.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(d)
    return deduped


def normalize_doctor(raw_doctor: Dict[str, Any], fetched_at_utc: str) -> Optional[NormalizedDoctor]:
    """Convert raw API doctor dict into our agreed normalized schema."""

    doctor_id = raw_doctor.get("id")
    name = raw_doctor.get("name")

    if not isinstance(doctor_id, int):
        return None
    if not isinstance(name, str) or not name.strip():
        return None

    on_leave_raw = raw_doctor.get("on_leave")
    on_future_leave_raw = raw_doctor.get("on_future_leave")

    try:
        doc = NormalizedDoctor(
            source_doctor_id=doctor_id,
            name=name.strip(),
            degree=_safe_str(raw_doctor.get("degree")),
            gender=_safe_str(raw_doctor.get("gender")),
            on_leave=bool(on_leave_raw == 1 or on_leave_raw is True),
            on_future_leave=bool(on_future_leave_raw == 1 or on_future_leave_raw is True),
            absent_from=_safe_str(raw_doctor.get("absent_from")),
            absent_to=_safe_str(raw_doctor.get("absent_to")),
            branches=_normalize_branch_list(raw_doctor),
            departments=_normalize_department_list(raw_doctor),
            schedule_days=_normalize_schedule_days(raw_doctor),
            fetched_at_utc=fetched_at_utc,
        )
        return doc
    except ValidationError:
        return None


def _extract_doctor_list(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Expected: payload["data"]["data"] is the list
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    doctors = data.get("data")
    if not isinstance(doctors, list):
        return []
    return [d for d in doctors if isinstance(d, dict)]


def fetch_doctors_page(
    client: httpx.Client,
    *,
    token: str,
    page: int,
    branch_id: Optional[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    params: Dict[str, Any] = {"token": token, "page": page}
    if branch_id is not None:
        params["branches"] = branch_id

    response = client.get(API_URL, params=params)
    response.raise_for_status()

    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("API returned non-object JSON")

    if payload.get("success") is not True:
        raise ValueError(f"API success=false: {payload!r}")

    doctors = _extract_doctor_list(payload)
    return doctors, payload


def fetch_all_doctors(
    *,
    token: str,
    branch_ids: Sequence[int],
    page_start: int,
    max_pages: int,
    timeout_seconds: float,
    sleep_seconds: float,
) -> List[NormalizedDoctor]:
    fetched_at = _now_utc_iso()

    # If no branches specified, we do a global fetch.
    branches_to_fetch: List[Optional[int]] = list(branch_ids) if branch_ids else [None]

    normalized_by_id: Dict[int, NormalizedDoctor] = {}

    with httpx.Client(timeout=timeout_seconds, headers={"User-Agent": "hospital-chatbot/1.0"}) as client:
        for branch_id in branches_to_fetch:
            page = page_start
            pages_seen = 0
            empty_pages_in_a_row = 0

            logger.info("Fetching doctors (branch=%s) starting at page=%s", branch_id, page_start)

            while True:
                if pages_seen >= max_pages:
                    raise RuntimeError(
                        f"Stopped after max_pages={max_pages} (branch={branch_id}). "
                        "Use --max-pages to increase if needed."
                    )

                try:
                    raw_doctors, payload = fetch_doctors_page(
                        client, token=token, page=page, branch_id=branch_id
                    )
                except httpx.HTTPStatusError as exc:
                    logger.error(
                        "HTTP error fetching page=%s branch=%s: %s", page, branch_id, exc
                    )
                    raise
                except (httpx.RequestError, ValueError) as exc:
                    logger.error(
                        "Request/parse error fetching page=%s branch=%s: %s", page, branch_id, exc
                    )
                    raise

                pages_seen += 1

                if not raw_doctors:
                    empty_pages_in_a_row += 1
                    # Some APIs can return empty pages transiently; allow 1 retry.
                    if empty_pages_in_a_row >= 2:
                        logger.info(
                            "No doctors returned for page=%s branch=%s; stopping.", page, branch_id
                        )
                        break
                else:
                    empty_pages_in_a_row = 0

                kept = 0
                dropped = 0
                for raw_doc in raw_doctors:
                    norm = normalize_doctor(raw_doc, fetched_at)
                    if norm is None:
                        dropped += 1
                        continue

                    existing = normalized_by_id.get(norm.source_doctor_id)
                    if existing is None:
                        normalized_by_id[norm.source_doctor_id] = norm
                        kept += 1
                        continue

                    # Merge: union branches/departments/schedule_days across branch fetches.
                    merged = _merge_doctors(existing, norm)
                    normalized_by_id[norm.source_doctor_id] = merged

                logger.info(
                    "Fetched page=%s branch=%s: raw=%s kept=%s dropped=%s",
                    page,
                    branch_id,
                    len(raw_doctors),
                    kept,
                    dropped,
                )

                # best-effort: rely on empty page termination. If API later adds last_page,
                # we can incorporate it safely here.
                page += 1
                time.sleep(sleep_seconds)

    # stable ordering
    return sorted(normalized_by_id.values(), key=lambda d: d.source_doctor_id)


def _merge_doctors(a: NormalizedDoctor, b: NormalizedDoctor) -> NormalizedDoctor:
    """Merge two records for the same doctor id, unioning list fields."""

    def merge_branches(xs: List[BranchRef], ys: List[BranchRef]) -> List[BranchRef]:
        by_id: Dict[int, BranchRef] = {x.id: x for x in xs}
        for y in ys:
            by_id.setdefault(y.id, y)
        # preserve original order from xs, then new from ys
        seen: Set[int] = set()
        out: List[BranchRef] = []
        for x in xs + ys:
            if x.id in seen:
                continue
            seen.add(x.id)
            out.append(by_id[x.id])
        return out

    def merge_depts(xs: List[DepartmentRef], ys: List[DepartmentRef]) -> List[DepartmentRef]:
        by_id: Dict[int, DepartmentRef] = {x.id: x for x in xs}
        for y in ys:
            by_id.setdefault(y.id, y)
        seen: Set[int] = set()
        out: List[DepartmentRef] = []
        for x in xs + ys:
            if x.id in seen:
                continue
            seen.add(x.id)
            out.append(by_id[x.id])
        return out

    def merge_days(xs: List[str], ys: List[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for d in xs + ys:
            key = d.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(d)
        return out

    # Prefer non-null-ish scalar fields from b if a is missing.
    return NormalizedDoctor(
        source=a.source,
        source_doctor_id=a.source_doctor_id,
        name=b.name or a.name,
        degree=b.degree or a.degree,
        gender=b.gender or a.gender,
        on_leave=a.on_leave or b.on_leave,
        on_future_leave=a.on_future_leave or b.on_future_leave,
        absent_from=b.absent_from or a.absent_from,
        absent_to=b.absent_to or a.absent_to,
        branches=merge_branches(a.branches, b.branches),
        departments=merge_depts(a.departments, b.departments),
        schedule_days=merge_days(a.schedule_days, b.schedule_days),
        fetched_at_utc=max(a.fetched_at_utc, b.fetched_at_utc),
    )


def write_doctors_json(doctors: Sequence[NormalizedDoctor], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "source": "populardiagnostic",
        "api_url": API_URL,
        "generated_at_utc": _now_utc_iso(),
        "count": len(doctors),
        "doctors": [d.model_dump(mode="json") for d in doctors],
    }

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch doctors from public hospital API.")
    parser.add_argument(
        "--token",
        type=str,
        default=os.getenv("POPULAR_DIAGNOSTIC_TOKEN"),
        help="Public session token for the API (or set POPULAR_DIAGNOSTIC_TOKEN).",
    )
    parser.add_argument(
        "--branch",
        dest="branches",
        type=int,
        action="append",
        default=[],
        help="Branch id to filter (repeatable). If omitted, fetch all branches.",
    )
    parser.add_argument(
        "--page-start",
        type=int,
        default=DEFAULT_PAGE_START,
        help=f"Starting page number (default: {DEFAULT_PAGE_START}).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=DEFAULT_MAX_PAGES,
        help=f"Safety cap for pages per branch (default: {DEFAULT_MAX_PAGES}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP timeout seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help=f"Sleep seconds between pages (default: {DEFAULT_SLEEP_SECONDS}).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path("data") / "doctors.json"),
        help="Output path (default: data/doctors.json).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    token = (args.token or "").strip()
    if not token:
        logger.error("Missing API token. Provide --token or set POPULAR_DIAGNOSTIC_TOKEN.")
        return 2

    try:
        doctors = fetch_all_doctors(
            token=token,
            branch_ids=args.branches,
            page_start=args.page_start,
            max_pages=args.max_pages,
            timeout_seconds=args.timeout,
            sleep_seconds=args.sleep,
        )
    except Exception as exc:
        logger.exception("Failed to fetch doctors: %s", exc)
        return 1

    out_path = Path(args.out)
    write_doctors_json(doctors, out_path)

    logger.info("Wrote %s doctors to %s", len(doctors), out_path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
