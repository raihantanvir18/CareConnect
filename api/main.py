from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI
from pydantic import BaseModel, ValidationError

from .chat_routes import router as chat_router
from .doctor_routes import Doctor, DoctorStore, router as doctor_router, set_store

from rag.retriever import load_vector_store
from utils.entity_resolution import build_norm_map


logger = logging.getLogger("hospital_chatbot.api")


class DoctorsFile(BaseModel):
    source: str
    generated_at_utc: str
    count: int
    dropped_invalid_count: int
    doctors: List[Doctor]


def load_doctors_clean(path: Path) -> DoctorStore:
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("doctors_clean.json must be a JSON object")

    try:
        parsed = DoctorsFile.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid doctors_clean.json schema: {exc}") from exc

    # Keep ordering stable by id
    doctors_sorted = sorted(parsed.doctors, key=lambda d: d.source_doctor_id)
    return DoctorStore(doctors=doctors_sorted)


@asynccontextmanager
async def lifespan(app: FastAPI):
    data_path = Path("data") / "doctors_clean.json"
    vector_store_dir = Path("data") / "vector_store"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if not data_path.exists():
        raise RuntimeError(
            f"Missing required file: {data_path.as_posix()}. "
            "Run: py -3.13 -m ingest.clean_doctors"
        )

    store = load_doctors_clean(data_path)
    set_store(store)

    logger.info("Loaded %s doctors from %s", len(store.doctors), data_path.as_posix())

    # Prepare RAG resources (optional: if store not built yet, chat hospital_info will return "I don't know").
    app.state.vector_store = None
    app.state.embedder = None
    try:
        if vector_store_dir.exists():
            app.state.vector_store = load_vector_store(vector_store_dir)
            logger.info("Loaded vector store from %s", vector_store_dir.as_posix())
    except Exception as exc:
        logger.warning("RAG vector store not available: %s", exc)

    # Precompute known branch/department/day names for intent filter extraction.
    branches = sorted({b.name for d in store.doctors for b in d.branches if b.name})
    departments = sorted({dep.name for d in store.doctors for dep in d.departments if dep.name})
    days = [
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
    ]
    app.state.known_branches = branches
    app.state.known_departments = departments
    app.state.known_days = days

    # Normalized reference sets/mappings for deterministic post-NLU correction.
    branch_norm_to_name, branch_norm_choices = build_norm_map(branches)
    dept_norm_to_name, dept_norm_choices = build_norm_map(departments)
    app.state.branch_norm_to_name = branch_norm_to_name
    app.state.branch_norm_choices = branch_norm_choices
    app.state.dept_norm_to_name = dept_norm_to_name
    app.state.dept_norm_choices = dept_norm_choices

    yield


app = FastAPI(
    title="Hospital Chatbot API",
    version="0.1.0",
    description="API-first backend for doctor directory search (no LLM/RAG).",
    lifespan=lifespan,
)

app.include_router(doctor_router)
app.include_router(chat_router)
