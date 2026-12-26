"""How often one user may ask. Kept in memory: a restart forgets it, which is fine for a pilot."""

import threading
import time
from collections import defaultdict, deque

DAY = 86_400


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, clock=time.monotonic):
        self.limits, self.clock = ((60, per_minute), (DAY, per_day)), clock
        self.seen: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def wait(self, user: str) -> int:
        """0 if this user may ask now, and then it counts. Otherwise the seconds to wait."""
        with self.lock:
            now = self.clock()
            for name in [n for n, times in self.seen.items() if times and now - times[-1] >= DAY]:
                del self.seen[name]  # so that the memory doesn't grow for ever
            times = self.seen[user]
            while times and now - times[0] >= DAY:
                times.popleft()
            for window, most in self.limits:
                recent = [t for t in times if now - t < window]
                if len(recent) >= most:
                    return int(window - (now - recent[-most])) + 1
            times.append(now)
            return 0
