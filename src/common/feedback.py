"""Feedback hook: store a user's rating, with personal details masked."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from common.privacy import redact


def record_feedback(project: str, helpful: bool, comment: str = "") -> dict:
    """Append one feedback row to FEEDBACK_PATH (default: feedback.jsonl) and return it."""
    row = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "project": project,
        "helpful": helpful,
        "comment": redact(comment),
    }
    path = Path(os.getenv("FEEDBACK_PATH", "feedback.jsonl"))
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row
