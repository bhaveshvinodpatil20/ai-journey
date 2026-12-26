"""The gateway's log: one JSON object on each line, one file for each day, gone after 14 days.

    logs/2026-12-26.jsonl

Everything is masked before it is written. `delete_user` takes every line of one person out: that is
what /delete in the bot does. The console (and so `docker logs`) gets a shorter line without the
user's code, because a line there can't be deleted afterwards.
"""

import json
import os
import re
import sys
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from src.privacy import mask_all

KEEP_DAYS = 14
DAY_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")
ON_CONSOLE = ("time", "event", "request_id", "status", "error", "kind", "intent", "seconds")


class LogStore:
    def __init__(self, folder: Path | str, keep_days: int = KEEP_DAYS, console=sys.stdout):
        self.folder, self.keep_days, self.console = Path(folder), keep_days, console
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()  # one process writes: run the gateway with one worker

    def write(self, event: str, **fields) -> dict:
        now = datetime.now(UTC)
        row = {"time": now.isoformat(timespec="milliseconds"), "event": event, **mask_all(fields)}
        with self.lock, open(self.folder / f"{now.date()}.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        if self.console:
            short = {key: row[key] for key in ON_CONSOLE if key in row}
            print(json.dumps(short, ensure_ascii=False), file=self.console, flush=True)
        return row

    def files(self) -> list[Path]:
        return sorted(p for p in self.folder.iterdir() if DAY_FILE.match(p.name))

    def rows(self) -> list[dict]:
        with self.lock:
            text = [path.read_text(encoding="utf-8") for path in self.files()]
        return [json.loads(line) for part in text for line in part.splitlines() if line]

    def purge(self, today: date | None = None) -> int:
        """Delete the files that are older than `keep_days`. Returns how many."""
        oldest = (today or datetime.now(UTC).date()) - timedelta(days=self.keep_days)
        with self.lock:
            old = [p for p in self.files() if date.fromisoformat(p.stem) < oldest]
            for path in old:
                path.unlink()
        return len(old)

    def delete_user(self, user: str) -> int:
        """Take every line of this user out of every file. Returns how many lines."""
        gone = 0
        with self.lock:
            for path in self.files():
                lines = path.read_text(encoding="utf-8").splitlines()
                kept = [line for line in lines if json.loads(line).get("user") != user]
                if len(kept) == len(lines):
                    continue
                gone += len(lines) - len(kept)
                # Write a new file first, so that a crash can't leave half a log.
                fresh = path.with_suffix(".tmp")
                fresh.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
                os.replace(fresh, path)
        return gone
