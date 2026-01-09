from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


DONT_KNOW = "I don’t have that information."


@dataclass(frozen=True)
class SafetyResult:
    allowed: bool
    message: Optional[str] = None


def check_emergency(message: str) -> Optional[str]:
    """Detect emergency intent.

    If detected, return a safe escalation message; otherwise None.
    """

    text = (message or "").lower()
    keywords = [
        "chest pain",
        "heart attack",
        "stroke",
        "unconscious",
        "fainting",
        "severe bleeding",
        "bleeding heavily",
        "difficulty breathing",
        "can't breathe",
        "cannot breathe",
        "shortness of breath",
        "suicidal",
        "overdose",
        "emergency",
    ]
    if any(k in text for k in keywords):
        return (
            "If this may be an emergency, please contact the hospital immediately or call your local emergency number. "
            "If you can, seek urgent medical care right now."
        )
    return None


def is_medical_advice_request(message: str) -> bool:
    text = (message or "").lower()
    keywords = [
        "diagnos",
        "symptom",
        "what do i have",
        "do i have",
        "treat",
        "treatment",
        "medicine",
        "medication",
        "dose",
        "dosing",
        "antibiotic",
        "prescribe",
        "cure",
        "home remedy",
    ]
    return any(k in text for k in keywords)


def is_doctor_ranking_request(message: str) -> bool:
    text = (message or "").lower()
    keywords = [
        "best doctor",
        "top doctor",
        "recommended doctor",
        "recommend a doctor",
        "who is the best",
        "best specialist",
        "top specialist",
    ]
    return any(k in text for k in keywords)
