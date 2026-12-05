"""Trading-session schedules for label-settled online adaptation."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class OnlineBlock:
    origin: int
    cutoff: int
    support: tuple[int, ...]
    query: tuple[int, ...]
    feedback: tuple[OnlineBlock, ...]


class SettledOnlineCalendar:
    def __init__(self, calendar, lookahead):
        self.dates = calendar.dates
        self.positions = {day: index for index, day in enumerate(self.dates)}
        self.lookahead = lookahead

    def support_bounds(self, origin, sessions):
        end = self.positions[origin] - self.lookahead
        return max(0, end - sessions), max(0, end)

    def require_settled(self, dates, cutoff):
        if any(self.positions[date] + self.lookahead > self.positions[cutoff] for date in dates):
            raise ValueError(f"online adaptation received a label not settled by {cutoff}")

    def blocks(self, start, end, *, sessions, sampled_dates):
        """Release a query block for feedback only after its last sampled label settles."""
        if self.positions[start] == 0:
            raise ValueError("online adaptation requires a trading session before the first prediction")
        pending = deque()
        for origin in range(self.positions[start], self.positions[end] + 1, sessions):
            date = self.dates[origin]
            cutoff = self.dates[origin - 1]
            left, right = self.support_bounds(date, sessions)
            support = tuple(day for day in self.dates[left:right] if day in sampled_dates)
            query = tuple(self.dates[origin:min(origin + sessions, self.positions[end] + 1)])
            ready = []
            while pending and pending[0][0] < origin:
                ready.append(pending.popleft()[1])
            block = OnlineBlock(date, cutoff, support, query, tuple(ready))
            labeled_query = tuple(day for day in query if day in sampled_dates)
            if labeled_query:
                # Keep no references to already consumed feedback.
                pending.append((self.positions[labeled_query[-1]] + self.lookahead,
                                OnlineBlock(date, cutoff, support, labeled_query, ())))
            yield block
