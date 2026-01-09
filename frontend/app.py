from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st


API_URL = "http://127.0.0.1:8000/chat"
TIMEOUT_SECONDS = 30.0


def build_doctor_table_rows(doctors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Prefer flattened fields (added by backend) so the table shows readable columns.
    preferred_keys = [
        "source_doctor_id",
        "name",
        "branch_names",
        "department_names",
        "schedule_days",
        "on_leave",
        "on_future_leave",
    ]

    rows: List[Dict[str, Any]] = []
    for doc in doctors:
        if not isinstance(doc, dict):
            continue
        row = {k: doc.get(k) for k in preferred_keys if k in doc}

        # Make schedule days readable in a table.
        if isinstance(row.get("schedule_days"), list):
            row["schedule_days"] = ", ".join(str(x) for x in row["schedule_days"] if x)
        # Fallback for older backend payloads that only include nested branches/departments.
        if "branch_names" not in row and isinstance(doc.get("branches"), list):
            row["branch_names"] = ", ".join(
                b.get("name") for b in doc["branches"] if isinstance(b, dict) and b.get("name")
            ) or None
        if "department_names" not in row and isinstance(doc.get("departments"), list):
            row["department_names"] = ", ".join(
                d.get("name") for d in doc["departments"] if isinstance(d, dict) and d.get("name")
            ) or None

        # If we didn't find any preferred columns, just show the raw row.
        rows.append(row or doc)

    return rows


def init_state() -> None:
    if "messages" not in st.session_state:
        # Each item: {"role": "user"|"assistant", "content": str, "raw": Optional[dict]}
        st.session_state.messages = []

    if "context" not in st.session_state:
        # Session-scoped context object to send to backend.
        # Backend is stateless; this lives only in the browser session.
        st.session_state.context = {}


def build_context_payload() -> Dict[str, Any]:
    # Keep it simple: pass the full chat transcript (role + content only).
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m.get("role") in {"user", "assistant"}
    ]

    return {
        **(st.session_state.context or {}),
        "history": history,
    }


def call_backend(message: str, context: Dict[str, Any]) -> Dict[str, Any]:
    payload = {"message": message, "context": context}

    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        resp = client.post(API_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()

    if not isinstance(data, dict):
        raise ValueError("Backend response is not a JSON object")

    # Expected shape:
    # {"type": "doctor_search"|"hospital_info", "answer": str, "data": optional}
    return data


def render_message(msg: Dict[str, Any]) -> None:
    role = msg.get("role")
    content = msg.get("content", "")

    if role not in {"user", "assistant"}:
        return

    with st.chat_message(role):
        st.markdown(content)

        # Optional: show structured payload for doctor search.
        raw = msg.get("raw")
        if role == "assistant" and isinstance(raw, dict) and raw.get("type") == "doctor_search":
            data = raw.get("data")
            if isinstance(data, dict):
                doctors = data.get("doctors")
                if isinstance(doctors, list) and doctors:
                    st.divider()
                    st.caption("Doctor search results (structured)")
                    st.dataframe(build_doctor_table_rows(doctors), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="CareConnect", page_icon="💬", layout="centered")
    init_state()

    st.markdown(
        """
        <style>
        /* Typography: use a clean, modern system font stack */
        html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
            font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Arial, "Noto Sans", "Liberation Sans", sans-serif;
        }

        h1, h2, h3 {
            letter-spacing: -0.02em;
        }

        h1 {
            font-weight: 750;
            margin-bottom: 0.25rem;
            text-align: center;
        }

        .cc-subtitle {
            text-align: center;
            margin-top: -0.25rem;
            margin-bottom: 1.25rem;
            color: rgba(229, 231, 235, 0.85);
            font-size: 0.95rem;
        }

        /* Slightly nicer spacing + readable chat container */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 860px;
        }

        /* Chat bubbles */
        [data-testid="stChatMessage"] {
            border-radius: 14px;
            padding: 0.25rem 0.25rem;
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            line-height: 1.5;
        }

        /* Make tables feel like cards */
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }

        /* Slightly round buttons/inputs */
        div.stButton > button, div.stTextInput > div > div > input {
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("CareConnect")
    st.markdown(
        '<div class="cc-subtitle">Chat assistant for doctor search and hospital information.</div>',
        unsafe_allow_html=True,
    )

    # Render chat history
    for m in st.session_state.messages:
        render_message(m)

    user_input = st.chat_input("Type your message…")
    if not user_input:
        return

    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    render_message(st.session_state.messages[-1])

    # Call backend and render assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                context_payload = build_context_payload()
                raw = call_backend(user_input, context_payload)

                answer = raw.get("answer")
                if not isinstance(answer, str) or not answer.strip():
                    answer = "I don’t have that information."

                st.markdown(answer)

                # If doctor search, optionally show structured results
                if raw.get("type") == "doctor_search" and isinstance(raw.get("data"), dict):
                    doctors = raw["data"].get("doctors")
                    if isinstance(doctors, list) and doctors:
                        st.divider()
                        st.caption("Doctor search results (structured)")
                        st.dataframe(build_doctor_table_rows(doctors), use_container_width=True)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "raw": raw}
                )
            except httpx.HTTPStatusError as exc:
                st.error(f"Backend error: {exc.response.status_code} {exc.response.text}")
            except httpx.RequestError as exc:
                st.error(f"Could not reach backend at {API_URL}. Is FastAPI running?\n\n{exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")


if __name__ == "__main__":
    main()
