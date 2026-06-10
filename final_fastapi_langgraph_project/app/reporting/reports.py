from __future__ import annotations

from app.core.config import settings
from app.core.utils import now
from app.graph import runtime


def add_session_event(session_id: str, event: dict) -> None:
    """Store a session event in memory."""

    runtime.SESSION_EVENTS.setdefault(session_id, [])
    runtime.SESSION_EVENTS[session_id].append(event)


def save_session_report(session_id: str) -> str:
    """Save a timestamped local report."""

    events = runtime.SESSION_EVENTS.get(session_id, [])
    report_file = settings.LOGS_DIR / f"session_report_{session_id}.txt"

    lines = []
    lines.append("FASTAPI LANGGRAPH MULTI-AGENT SESSION REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated At: {now()}")
    lines.append("")

    for event in events:
        lines.append("=" * 80)
        lines.append(f"Time: {event.get('time', '')}")
        lines.append(f"Question: {event.get('question', '')}")
        lines.append(f"Input Safety: {event.get('input_safety', '')}")
        lines.append(f"Input Reason: {event.get('input_reason', '')}")
        lines.append(f"Output Safety: {event.get('output_safety', '')}")
        lines.append(f"Output Reason: {event.get('output_reason', '')}")
        lines.append(f"Sources: {', '.join(event.get('sources', [])) or 'None'}")
        lines.append("")
        lines.append("Answer:")
        lines.append(event.get("answer", ""))
        lines.append("")
        lines.append("Trace:")
        lines.extend(event.get("trace", []))
        lines.append("")

    report_file.write_text("\n".join(lines), encoding="utf-8")

    return str(report_file)
