"""
Time per decision from Showdown's battle timer.

When the timer is on, Showdown tells each player, with every request, how long it has:
"Time left: 55 sec this turn | 380 sec total | 90 sec grace" (VGC: 7 minutes of Your Time per game,
at most 55 s per turn, 90 s for team preview). The search gets the configured budget (default 30 s)
while there's plenty of time, and less as the game's total runs down: the time left, minus a
reserve, shared over the decisions still expected in the game, and never past the turn's own limit
(minus a margin for the network and for sending the choice). With the timer off, it always gets the
budget.
"""

import re
import time
from dataclasses import dataclass

from poke_env.battle import DoubleBattle

TIMER_LINE = re.compile(r"Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?")

# Decisions still to come in a game, by Pokemon left on both sides: the 75th percentile over 262
# bot-vs-bot arena games (median game: 10 decisions; 90th percentile: 14)
REMAINING_DECISIONS = {8: 12, 7: 9, 6: 7, 5: 6, 4: 4, 3: 2, 2: 2, 1: 1}


@dataclass
class TimerState:
    turn_left: float  # seconds for this decision
    total_left: float  # seconds left in the game, grace included
    received: float  # time.time() when the message arrived


def parse(message: str, now: float | None = None) -> TimerState | None:
    """The "|inactive|Time left: ..." message Showdown sends a player with each request."""
    m = TIMER_LINE.search(message)
    if m is None:
        return None
    turn, total, grace = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    return TimerState(turn, total + grace, time.time() if now is None else now)


def pokemon_left(battle: DoubleBattle) -> int:
    """Pokemon still able to battle on both sides (4 brought each in VGC)."""
    own = 4 - sum(1 for m in battle.team.values() if m.fainted)
    opp = 4 - sum(1 for m in battle.opponent_team.values() if m.fainted)
    return max(1, own) + max(0, opp)


@dataclass
class TimeSchedule:
    budget: float = 30.0  # seconds per decision while there's time
    turn_margin: float = 5.0  # seconds left unused on the turn's own clock
    reserve: float = 15.0  # seconds of the game's total never planned for
    minimum: float = 3.0  # least time to plan per decision while the turn clock allows it
    switch_budget: float = 10.0  # most seconds for replacing a fainted Pokemon (a much smaller choice)

    def seconds(self, timer: TimerState | None, left: int, switch: bool = False) -> float:
        """Seconds to plan for this decision, from when Showdown started its clock."""
        budget = min(self.budget, self.switch_budget) if switch else self.budget
        if timer is None:
            return budget
        remaining = REMAINING_DECISIONS.get(min(left, 8), 1)
        share = max(self.minimum, (timer.total_left - self.reserve) / remaining)
        return max(0.0, min(budget, share, timer.turn_left - self.turn_margin))

    def deadline(self, started: float, timer: TimerState | None, left: int, switch: bool = False) -> float:
        """time.time() to finish the search by (`switch`: a replacement decision). A timer message
        from before this decision (this one's hasn't arrived yet) still bounds the total, and its
        turn limit is used as is."""
        if timer is None:
            return started + self.seconds(None, left, switch)
        anchor = timer.received if timer.received >= started - 2.0 else started
        return anchor + self.seconds(timer, left, switch)
