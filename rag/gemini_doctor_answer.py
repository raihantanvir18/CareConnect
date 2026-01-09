from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from google import genai


logger = logging.getLogger("hospital_chatbot.rag.gemini_doctor_answer")


DEFAULT_DOCTOR_MODEL = os.getenv("GEMINI_DOCTOR_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))


def generate_doctor_search_answer(
    *,
    question: str,
    doctors: List[Dict[str, Any]],
    filters: Optional[Dict[str, Optional[str]]] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_DOCTOR_MODEL,
    temperature: float = 0.2,
) -> Optional[str]:
    """Use Gemini to write the *final wording* for doctor_search.

    Important:
    - Doctor selection/filtering MUST remain deterministic outside this function.
    - This function only turns a provided list of doctors into a user-friendly response.

    Safety requirements enforced by prompt:
    - No doctor ranking/recommendations.
    - No medical diagnosis or treatment advice.
    - Use only the provided doctor list; do not invent doctors.

    Returns:
        A string answer, or None on failure/invalid output.
    """

    q = (question or "").strip()
    if not q:
        return None

    if not doctors:
        return None

    # Sanitize the doctor payload to the minimum required for formatting.
    sanitized: List[Dict[str, Any]] = []
    allowed_ids: List[int] = []
    for d in doctors:
        if not isinstance(d, dict):
            continue
        did = d.get("source_doctor_id")
        if not isinstance(did, int):
            continue

        allowed_ids.append(did)
        sanitized.append(
            {
                "source_doctor_id": did,
                "name": d.get("name"),
                "degree": d.get("degree"),
                "gender": d.get("gender"),
                "branch_names": d.get("branch_names"),
                "department_names": d.get("department_names"),
                "schedule_days": d.get("schedule_days"),
                "on_leave": d.get("on_leave"),
                "on_future_leave": d.get("on_future_leave"),
                "absent_from": d.get("absent_from"),
                "absent_to": d.get("absent_to"),
            }
        )

    if not sanitized:
        return None

    filters = filters or {}

    prompt = _build_doctor_prompt(question=q, doctors=sanitized, filters=filters)

    key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Missing Gemini API key. Set GEMINI_API_KEY (recommended) or GOOGLE_API_KEY.")

    client = genai.Client(api_key=key)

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

            retry_s = float(2 ** (attempt - 1))
            retry_s = max(0.5, min(retry_s, 10.0))
            logger.warning(
                "Gemini rate-limited for doctor_search (attempt %s/%s). Retrying in %.1fs",
                attempt,
                max_attempts,
                retry_s,
            )
            time.sleep(retry_s)

    if response is None:
        raise last_exc or RuntimeError("Gemini generation failed")

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        return None

    # Basic validation: ensure it only references IDs we provided.
    # We require every listed doctor line to start with: "- [<id>]"
    mentioned_ids = [int(x) for x in re.findall(r"\[([0-9]+)\]", text)]
    if mentioned_ids:
        allowed = set(allowed_ids)
        if any(mid not in allowed for mid in mentioned_ids):
            logger.warning("Gemini doctor_search answer mentioned unknown doctor IDs; falling back")
            return None

    return text


def _build_doctor_prompt(*, question: str, doctors: List[Dict[str, Any]], filters: Dict[str, Optional[str]]) -> str:
    # Keep this prompt short and strict: we want formatting, not reasoning.
    # Also: do not ask Gemini to rank, recommend, or infer.
    filter_lines: List[str] = []
    for k in ("doctor_name", "branch", "department", "day"):
        v = (filters.get(k) or "").strip() if isinstance(filters, dict) else ""
        if v:
            filter_lines.append(f"- {k}: {v}")

    filter_block = "\n".join(filter_lines) if filter_lines else "(none)"

    # Render doctors in a compact machine-readable way.
    doctor_lines: List[str] = []
    for d in doctors:
        did = d.get("source_doctor_id")
        name = d.get("name") or ""
        degree = d.get("degree") or ""
        gender = d.get("gender") or ""
        branches = d.get("branch_names") or ""
        depts = d.get("department_names") or ""
        days = d.get("schedule_days") or []
        if isinstance(days, list):
            days_str = ", ".join(str(x) for x in days if x)
        else:
            days_str = str(days) if days else ""

        leave = ""
        if d.get("on_leave") is True:
            leave = "ON LEAVE"
        elif d.get("on_future_leave") is True:
            leave = "FUTURE LEAVE"

        absent_from = d.get("absent_from") or ""
        absent_to = d.get("absent_to") or ""
        absent = ""
        if absent_from or absent_to:
            absent = f"ABSENT_FROM={absent_from} ABSENT_TO={absent_to}".strip()

        doctor_lines.append(
            f"ID={did} | NAME={name} | DEGREE={degree} | GENDER={gender} | BRANCHES={branches} | DEPTS={depts} | DAYS={days_str} | LEAVE={leave} | {absent}".strip()
        )

    doctors_block = "\n".join(doctor_lines)

    return (
        "You are a hospital assistant. Your job is ONLY to answer the user's doctor-related question using the provided doctor search results.\n"
        "You must follow these rules:\n"
        "- Do NOT rank, recommend, or say who is best.\n"
        "- Do NOT provide medical advice, diagnosis, or treatment.\n"
        "- Use ONLY the provided doctors list; do not invent any doctor.\n"
        "- Keep the same order as provided.\n"
        "- If the user asks for information not present in the doctors list (e.g., phone number, chamber/room, fees, booking URL), say it is not available in the provided data.\n"
        "- Output format must be:\n"
        "  1) One short paragraph that directly addresses the user's question using available fields (degree/gender/branch/department/schedule/leave dates).\n"
        "  2) A bullet list. Each bullet MUST start with: - [<ID>] <Doctor Name> — then include any available: Degree, Gender, Branch, Dept, Days, Leave.\n"
        "If a field is empty, omit that part for that doctor.\n\n"
        f"User question: {question}\n\n"
        f"Applied filters:\n{filter_block}\n\n"
        "Doctors (authoritative list):\n"
        f"{doctors_block}\n"
    )
