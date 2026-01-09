from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field


logger = logging.getLogger("hospital_chatbot.api.doctor_routes")

router = APIRouter(tags=["doctors"])


class BranchRef(BaseModel):
    id: int
    name: str


class DepartmentRef(BaseModel):
    id: int
    name: str


class Doctor(BaseModel):
    source: str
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


class DoctorsResponse(BaseModel):
    count: int
    doctors: List[Doctor]


class DoctorStore(BaseModel):
    """In-memory store injected via dependency.

    Keep it simple for now: scan-and-filter over ~3k items is fast.
    """

    doctors: List[Doctor]


_STORE: Optional[DoctorStore] = None


def set_store(store: DoctorStore) -> None:
    global _STORE
    _STORE = store


def get_store() -> DoctorStore:
    if _STORE is None:
        raise HTTPException(status_code=503, detail="Doctor data not loaded")
    return _STORE


def _matches_branch(doctor: Doctor, branch: str) -> bool:
    target = branch.strip().lower()
    if not target:
        return True
    return any(b.name.strip().lower() == target for b in doctor.branches)


def _matches_department(doctor: Doctor, department: str) -> bool:
    target = department.strip().lower()
    if not target:
        return True
    return any(d.name.strip().lower() == target for d in doctor.departments)


def _matches_day(doctor: Doctor, day: str) -> bool:
    target = day.strip().lower()
    if not target:
        return True
    return any(s.strip().lower() == target for s in doctor.schedule_days)


@router.get("/doctors", response_model=DoctorsResponse)
def list_doctors(
    branch: Optional[str] = Query(default=None, description="Filter by branch name (exact, case-insensitive)."),
    department: Optional[str] = Query(
        default=None, description="Filter by department/specialty name (exact, case-insensitive)."
    ),
    day: Optional[str] = Query(default=None, description="Filter by schedule day (exact, case-insensitive)."),
    store: DoctorStore = Depends(get_store),
) -> DoctorsResponse:
    filtered: List[Doctor] = []

    for doctor in store.doctors:
        if branch and not _matches_branch(doctor, branch):
            continue
        if department and not _matches_department(doctor, department):
            continue
        if day and not _matches_day(doctor, day):
            continue
        filtered.append(doctor)

    return DoctorsResponse(count=len(filtered), doctors=filtered)
