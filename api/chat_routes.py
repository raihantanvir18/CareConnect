from __future__ import annotations

import logging
import os
import re
import unicodedata
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from api.doctor_routes import Doctor, DoctorStore, get_store
from rag.gemini_client import generate_rag_answer
from rag.gemini_doctor_answer import generate_doctor_search_answer
from rag.gemini_nlu import gemini_classify_and_extract
from rag.retriever import (
    SentenceTransformerEmbeddings,
    VectorStore,
    load_vector_store,
    retrieve,
)
from utils.intent import detect_intent, extract_doctor_filters
from utils.fuzzy import extract_name_candidate, match_doctor_names, normalize_for_match
from utils.entity_resolution import resolve_entity
from utils.safety import DONT_KNOW, check_emergency, is_doctor_ranking_request, is_medical_advice_request


logger = logging.getLogger("hospital_chatbot.api.chat_routes")

router = APIRouter(tags=["chat"])


def _is_simple_greeting(message: str) -> bool:
    """Return True only when the message is essentially a greeting.

    This avoids hijacking real questions like: "hi, is Dr X available Friday?".
    """

    text = (message or "").strip().lower()
    if not text:
        return False

    # Remove common punctuation so we can match short greetings.
    text = re.sub(r"[\s,.;:!?\-_/\\]+", " ", text).strip()

    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "assalamu alaikum",
        "as-salamu alaykum",
        "salam",
        "slm",
        "hola",
        "হাই",
        "হ্যালো",
        "সালাম",
        "আসসালামু আলাইকুম",
    }

    if text in greetings:
        return True

    # Allow very short variants like "hi there" / "hello sir".
    tokens = [t for t in text.split() if t]
    if len(tokens) <= 3:
        allowed = {
            "hi",
            "hello",
            "hey",
            "there",
            "sir",
            "madam",
            "bro",
            "bhai",
            "apu",
            "assalamu",
            "alaikum",
            "salam",
            "হাই",
            "হ্যালো",
            "সালাম",
            "আসসালামু",
            "আলাইকুম",
        }
        return all(t in allowed for t in tokens)

    return False


class ChatRequest(BaseModel):
    message: str = Field(..., description="User input")
    context: Optional[Dict[str, Any]] = Field(
        default=None, description="Optional session-scoped context provided by the client"
    )


class DoctorSummary(BaseModel):
    source_doctor_id: int
    name: str
    degree: Optional[str] = None
    gender: Optional[str] = None
    branch_names: Optional[str] = None
    department_names: Optional[str] = None
    on_leave: Optional[bool] = None
    on_future_leave: Optional[bool] = None
    absent_from: Optional[str] = None
    absent_to: Optional[str] = None
    schedule_days: Optional[List[str]] = None
    branches: List[Dict[str, Any]]
    departments: List[Dict[str, Any]]


class DoctorSearchData(BaseModel):
    total_matches: int
    filters: Dict[str, Optional[str]]
    doctors: List[DoctorSummary]


class ChatResponse(BaseModel):
    type: Literal["doctor_search", "hospital_info"]
    answer: str
    data: Optional[DoctorSearchData] = None


def _get_vector_store(request: Request) -> Optional[VectorStore]:
    return getattr(request.app.state, "vector_store", None)


def _get_embedder(request: Request) -> Optional[SentenceTransformerEmbeddings]:
    return getattr(request.app.state, "embedder", None)


def _get_or_create_embedder(request: Request) -> SentenceTransformerEmbeddings:
    embedder = _get_embedder(request)
    if embedder is None:
        embedder = SentenceTransformerEmbeddings()
        request.app.state.embedder = embedder
    return embedder


def _get_known_branches(request: Request) -> List[str]:
    return getattr(request.app.state, "known_branches", [])


def _get_known_departments(request: Request) -> List[str]:
    return getattr(request.app.state, "known_departments", [])


def _get_known_days(request: Request) -> List[str]:
    return getattr(request.app.state, "known_days", [])


def _filter_by_branch(doctors: List[Doctor], branch: str) -> List[Doctor]:
    target = branch.strip().lower()
    return [
        d
        for d in doctors
        if any(b.name.strip().lower() == target for b in d.branches)
    ]


def _filter_by_department(doctors: List[Doctor], department: str) -> List[Doctor]:
    target = department.strip().lower()
    return [
        d
        for d in doctors
        if any(dep.name.strip().lower() == target for dep in d.departments)
    ]


def _filter_by_day(doctors: List[Doctor], day: str) -> List[Doctor]:
    target = day.strip().lower()
    return [
        d
        for d in doctors
        if any(s.strip().lower() == target for s in d.schedule_days)
    ]


def _is_specific_person_lookup(name_candidate: str) -> bool:
    normalized = normalize_for_match(name_candidate)
    if not normalized:
        return False

    tokens = [t for t in normalized.split() if t]
    if not tokens:
        return False

    stopwords = {
        "dr",
        "doctor",
        "prof",
        "professor",
        "md",
        "m",
        "d",
        "associate",
        "ডা",
    }
    meaningful = [t for t in tokens if t not in stopwords]

    # If we have 3+ meaningful name tokens, treat this as a specific person lookup.
    return len(meaningful) >= 3


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    request: Request,
    store: DoctorStore = Depends(get_store),
) -> ChatResponse:
    message = (payload.message or "").strip()

    if _is_simple_greeting(message):
        return ChatResponse(
            type="hospital_info",
            answer=(
                "Hello! I can help you with:\n"
                "- Finding doctors (by name, branch, department, or schedule day)\n"
                "- Hospital information (services, branches, policies, FAQs)\n\n"
                "Try: ‘Do you know Dr. Md. Adnan Islam?’ or ‘Cardiology doctors in Dhanmondi on Monday’."
            ),
            data=None,
        )

    emergency_msg = check_emergency(message)
    if emergency_msg:
        return ChatResponse(type="hospital_info", answer=emergency_msg, data=None)

    if is_doctor_ranking_request(message):
        return ChatResponse(
            type="doctor_search",
            answer=(
                "I can help you find doctors by branch, department, or schedule. "
                "I can’t rank or recommend specific doctors."
            ),
            data=None,
        )

    known_branches = _get_known_branches(request)
    known_departments = _get_known_departments(request)
    known_days = _get_known_days(request)

    # Optional Gemini NLU (first call) for intent + slot extraction.
    # Enabled only when ENABLE_GEMINI_NLU is truthy; otherwise fallback to existing heuristics.
    nlu = None
    if os.getenv("ENABLE_GEMINI_NLU", "").strip().lower() in {"1", "true", "yes", "on"}:
        try:
            nlu = gemini_classify_and_extract(
                message=message,
                known_branches=known_branches,
                known_departments=known_departments,
                known_days=known_days,
            )
        except Exception as exc:
            logger.warning("Gemini NLU failed; falling back to local routing: %s", exc)
            nlu = None

    if nlu is not None:
        intent = nlu.intent
    else:
        # Routing override (ONLY affects intent selection; does not change filtering logic).
        # If the message strongly looks like a doctor-name query, force doctor_search.
        raw_norm = unicodedata.normalize("NFKC", message).lower()
        force_doctor_search = False

        # 1) Explicit title keywords.
        if re.search(r"\bdr\b|\bdoctor\b", raw_norm) or ("ডা" in raw_norm):
            force_doctor_search = True

        # 2) Otherwise, if message has >=2 name-like tokens (excluding branch/department/day).
        if not force_doctor_search:
            normalized_known = {
                *(normalize_for_match(b) for b in known_branches),
                *(normalize_for_match(d) for d in known_departments),
                *(normalize_for_match(dy) for dy in known_days),
            }

            stopwords = {
                # English common non-name tokens
                "what",
                "how",
                "where",
                "when",
                "why",
                "which",
                "service",
                "services",
                "available",
                "hospital",
                "branch",
                "branches",
                "department",
                "departments",
                "doctor",
                "doctors",
                "appointment",
                "schedule",
                "timing",
                "timings",
                "time",
                "fee",
                "price",
                "cost",
                "policy",
                "policies",
                "help",
                "details",
                # Bengali common non-name tokens
                "কি",
                "কী",
                "কিভাবে",
                "কোথায়",
                "কোথায়",
                "কখন",
                "কেন",
                "সেবা",
                "সার্ভিস",
                "সময়",
                "সময়",
                "ফি",
                "দাম",
                "খরচ",
                "নীতি",
                "তথ্য",
                "সাহায্য",
                "জরুরি",
            }

            normalized_msg = normalize_for_match(message)
            tokens = [t for t in normalized_msg.split() if t]
            name_like = [
                t
                for t in tokens
                if len(t) >= 2 and t.isalpha() and t not in stopwords and t not in normalized_known
            ]
            if len(name_like) >= 2:
                force_doctor_search = True

        intent = "doctor_search" if force_doctor_search else detect_intent(message)

    # Hard safety refusals (no LLM) apply to hospital-info questions.
    # Doctor-search queries may legitimately contain department names like "Chest Medicine".
    if intent == "hospital_info" and is_medical_advice_request(message):
        return ChatResponse(
            type="hospital_info",
            answer=(
                "I can help with hospital information (services, branches, policies, FAQs) or finding a doctor. "
                "For medical advice, diagnosis, or treatment decisions, please consult a licensed clinician."
            ),
            data=None,
        )

    if intent == "doctor_search":
        extracted = extract_doctor_filters(
            message,
            known_branches=known_branches,
            known_departments=known_departments,
            known_days=known_days,
        )

        # If Gemini NLU is enabled and returned slots, deterministically validate/correct them
        # before passing into the existing filter pipeline.
        if nlu is not None and nlu.intent == "doctor_search":
            branch_map = getattr(request.app.state, "branch_norm_to_name", {})
            branch_choices = getattr(request.app.state, "branch_norm_choices", [])
            dept_map = getattr(request.app.state, "dept_norm_to_name", {})
            dept_choices = getattr(request.app.state, "dept_norm_choices", [])

            raw_branch = nlu.branch
            raw_dept = nlu.department

            branch_res = resolve_entity(
                raw_branch,
                norm_to_canonical=branch_map,
                norm_choices=branch_choices,
                score_cutoff=85,
            )
            dept_res = resolve_entity(
                raw_dept,
                norm_to_canonical=dept_map,
                norm_choices=dept_choices,
                score_cutoff=85,
            )

            # Ambiguous: ask user to clarify and do NOT proceed with filtering.
            if branch_res.status == "ambiguous":
                opts = branch_res.options or []
                options_text = ", ".join(opts[:8]) if opts else ""
                return ChatResponse(
                    type="doctor_search",
                    answer=(
                        "Which branch did you mean? "
                        + (f"Options: {options_text}" if options_text else "Please type the branch name again.")
                    ),
                    data=None,
                )

            if dept_res.status == "ambiguous":
                opts = dept_res.options or []
                options_text = ", ".join(opts[:8]) if opts else ""
                return ChatResponse(
                    type="doctor_search",
                    answer=(
                        "Which department did you mean? "
                        + (f"Options: {options_text}" if options_text else "Please type the department name again.")
                    ),
                    data=None,
                )

            # Discarded: ask user to recheck spelling and do NOT proceed with filtering.
            if raw_branch and branch_res.status == "discarded":
                return ChatResponse(
                    type="doctor_search",
                    answer=(
                        f"I couldn’t recognize the branch name '{raw_branch}'. "
                        "Please recheck the spelling and try again."
                    ),
                    data=None,
                )

            if raw_dept and dept_res.status == "discarded":
                return ChatResponse(
                    type="doctor_search",
                    answer=(
                        f"I couldn’t recognize the department name '{raw_dept}'. "
                        "Please recheck the spelling and try again."
                    ),
                    data=None,
                )

            resolved_branch = branch_res.value
            resolved_dept = dept_res.value

            extracted = type(extracted)(
                branch=resolved_branch or extracted.branch,
                department=resolved_dept or extracted.department,
                day=nlu.day or extracted.day,
            )

        # 1) Start with ALL doctors
        candidates: List[Doctor] = list(store.doctors)

        # 2) Optional fuzzy name narrowing (assistive only)
        # Name candidate can come from Gemini NLU (if enabled), otherwise heuristic extraction.
        # Important: if Gemini NLU explicitly returns doctor_name=null for doctor_search, we do NOT
        # attempt heuristic name extraction (to avoid spurious tokens like "and" triggering fuzz).
        if nlu is not None and nlu.intent == "doctor_search":
            name_candidate = normalize_for_match(nlu.doctor_name) if nlu.doctor_name else None
            if name_candidate == "":
                name_candidate = None

            # Deterministic refinement: if the original message contains a more specific name phrase
            # (e.g., includes "md" token or additional name tokens), prefer it.
            if nlu.doctor_name:
                heuristic = extract_name_candidate(
                    message,
                    known_branches=known_branches,
                    known_departments=known_departments,
                    known_days=known_days,
                )
                if heuristic:
                    base_tokens = (name_candidate or "").split()
                    heuristic_tokens = heuristic.split()

                    heuristic_has_md = "md" in heuristic_tokens
                    base_has_md = "md" in base_tokens

                    is_more_specific = False
                    if heuristic_has_md and not base_has_md:
                        is_more_specific = True
                    elif len(heuristic_tokens) >= max(3, len(base_tokens) + 1):
                        is_more_specific = True

                    if is_more_specific:
                        name_candidate = heuristic
        else:
            name_candidate = extract_name_candidate(
                message,
                known_branches=known_branches,
                known_departments=known_departments,
                known_days=known_days,
            )

        # Guard: don't treat a branch/department/day token as a doctor name.
        if name_candidate:
            normalized_name = normalize_for_match(name_candidate)
            normalized_known = {
                *(normalize_for_match(b) for b in known_branches),
                *(normalize_for_match(d) for d in known_departments),
                *(normalize_for_match(dy) for dy in known_days),
            }
            if normalized_name in normalized_known:
                name_candidate = None

        fuzzy_matches = []
        if name_candidate:
            is_specific = _is_specific_person_lookup(name_candidate)
            score_cutoff = 90 if is_specific else 80
            id_to_name = {d.source_doctor_id: d.name for d in store.doctors}
            fuzzy_matches = match_doctor_names(
                name_candidate,
                doctor_id_to_name=id_to_name,
                score_cutoff=score_cutoff,
                limit=25,
            )

            # If no matches, keep candidate set unchanged.
            if fuzzy_matches:
                matched_ids = {m.source_doctor_id for m in fuzzy_matches}
                candidates = [d for d in candidates if d.source_doctor_id in matched_ids]

        # 3) Apply remaining filters sequentially (AND)
        if extracted.branch:
            candidates = _filter_by_branch(candidates, extracted.branch)

        if extracted.department:
            candidates = _filter_by_department(candidates, extracted.department)

        if extracted.day:
            candidates = _filter_by_day(candidates, extracted.day)

        # Deterministic ordering: never rank doctors.
        candidates_sorted = sorted(candidates, key=lambda d: d.source_doctor_id)

        filters = {
            "doctor_name": name_candidate,
            "branch": extracted.branch,
            "department": extracted.department,
            "day": extracted.day,
        }

        def to_summary(doc: Doctor, *, include_schedule: bool) -> DoctorSummary:
            branch_names = ", ".join(sorted({b.name for b in doc.branches if b.name})) or None
            department_names = ", ".join(sorted({d.name for d in doc.departments if d.name})) or None
            return DoctorSummary(
                source_doctor_id=doc.source_doctor_id,
                name=doc.name,
                degree=doc.degree,
                gender=doc.gender,
                branch_names=branch_names,
                department_names=department_names,
                on_leave=doc.on_leave,
                on_future_leave=doc.on_future_leave,
                absent_from=doc.absent_from,
                absent_to=doc.absent_to,
                schedule_days=doc.schedule_days if include_schedule else None,
                branches=[b.model_dump(mode="json") for b in doc.branches],
                departments=[d.model_dump(mode="json") for d in doc.departments],
            )

        # 4) Decide response ONLY after all filters
        count = len(candidates_sorted)

        def maybe_llm_answer(
            *,
            fallback_answer: str,
            doctors_for_llm: List[DoctorSummary],
            filters_for_llm: Dict[str, Optional[str]],
        ) -> str:
            if os.getenv("ENABLE_GEMINI_DOCTOR_ANSWER", "").strip().lower() not in {"1", "true", "yes", "on"}:
                return fallback_answer

            try:
                sanitized = [
                    {
                        "source_doctor_id": d.source_doctor_id,
                        "name": d.name,
                        "degree": d.degree,
                        "gender": d.gender,
                        "branch_names": d.branch_names,
                        "department_names": d.department_names,
                        "schedule_days": d.schedule_days,
                        "on_leave": d.on_leave,
                        "on_future_leave": d.on_future_leave,
                        "absent_from": d.absent_from,
                        "absent_to": d.absent_to,
                    }
                    for d in doctors_for_llm
                ]
                llm = generate_doctor_search_answer(
                    question=message,
                    doctors=sanitized,
                    filters=filters_for_llm,
                )
                return llm.strip() if isinstance(llm, str) and llm.strip() else fallback_answer
            except Exception as exc:
                logger.warning("Gemini doctor_search answer failed; using deterministic fallback: %s", exc)
                return fallback_answer
        if count == 0:
            if name_candidate and not fuzzy_matches:
                answer = (
                    "I couldn’t match that doctor name. Please check the spelling "
                    "or provide more of the name, and optionally add branch/department/day."
                )
            else:
                answer = (
                    "I couldn’t find any doctors matching your request. "
                    "Try refining by branch, department, day, or a more specific doctor name."
                )

            return ChatResponse(
                type="doctor_search",
                answer=answer,
                data=DoctorSearchData(total_matches=0, filters=filters, doctors=[]),
            )

        if count == 1:
            doc = candidates_sorted[0]
            doctor_summary = to_summary(doc, include_schedule=True)
            answer = maybe_llm_answer(
                fallback_answer="Here is the doctor that matches your request.",
                doctors_for_llm=[doctor_summary],
                filters_for_llm=filters,
            )
            return ChatResponse(
                type="doctor_search",
                answer=answer,
                data=DoctorSearchData(
                    total_matches=1,
                    filters=filters,
                    doctors=[doctor_summary],
                ),
            )

        max_return = 10
        doctors_out = [to_summary(d, include_schedule=True) for d in candidates_sorted[:max_return]]

        if 2 <= count <= 10:
            answer = maybe_llm_answer(
                fallback_answer=f"Found {count} doctor(s) matching your request.",
                doctors_for_llm=doctors_out,
                filters_for_llm=filters,
            )
        else:
            answer = maybe_llm_answer(
                fallback_answer=(
                    f"Found {count} doctor(s). Showing {max_return}. "
                    "Please narrow your request by adding branch, department, day, or a more specific name."
                ),
                doctors_for_llm=doctors_out,
                filters_for_llm=filters,
            )

        return ChatResponse(
            type="doctor_search",
            answer=answer,
            data=DoctorSearchData(
                total_matches=count,
                filters=filters,
                doctors=doctors_out,
            ),
        )

    # hospital_info
    vector_store = _get_vector_store(request)
    embedder = _get_or_create_embedder(request)

    if vector_store is None:
        # No store available -> cannot answer from context.
        return ChatResponse(type="hospital_info", answer=DONT_KNOW, data=None)

    ctx = retrieve(vector_store, query=message, embedder=embedder, top_k=5)

    # If nothing retrieved, must say we don't know.
    if not ctx:
        return ChatResponse(type="hospital_info", answer=DONT_KNOW, data=None)

    # Gemini sees ONLY hospital context chunks, never doctor data.
    try:
        answer = generate_rag_answer(question=message, contexts=ctx)
    except Exception as exc:
        logger.error("Gemini generation failed: %s", exc)
        return ChatResponse(type="hospital_info", answer=DONT_KNOW, data=None)

    return ChatResponse(type="hospital_info", answer=answer, data=None)
