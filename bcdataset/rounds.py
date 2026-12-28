"""Best-of-three round detection and per-round outcomes.

The public replays in this dataset are matches; ``steps`` covers up to three
rounds (the current observation carries ``round``).  The top-level
``rewards`` are the match result, while ``players[*].win`` at the first
observation of a later round reveals the prior round's winner.

For rounds followed by another round, the winner is the seat whose ``win``
counter increased.  For the final round, the match winner is used (for a
best-of-three match the last round is the decisive round when it is played;
for a 2-0 match the last round is also the match winner's round).
"""

from __future__ import annotations

from typing import Any, Mapping


def _round_of_obs(obs: Mapping[str, Any]) -> int | None:
    cur = obs.get("current") or {}
    value = cur.get("round")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _first_round_win_flags(steps: list) -> dict[int, tuple[int, int]]:
    first: dict[int, tuple[int, int]] = {}
    for step in steps:
        for entry in step or []:
            cur = ((entry or {}).get("observation") or {}).get("current")
            if not cur:
                continue
            r = cur.get("round")
            if r is None:
                continue
            r = int(r)
            if r in first:
                continue
            players = cur.get("players") or []
            flags = tuple(
                int(players[i].get("win") or 0) if i < len(players) else 0
                for i in (0, 1)
            )
            first[r] = flags
    return first


def match_winner(rewards: list) -> int | None:
    if len(rewards) < 2:
        return None
    if rewards[0] is None or rewards[1] is None:
        return None
    try:
        a, b = float(rewards[0]), float(rewards[1])
    except (TypeError, ValueError):
        return None
    if a > b:
        return 0
    if b > a:
        return 1
    return None


def round_winners(steps: list, rewards: list) -> dict[int, int | None]:
    first = _first_round_win_flags(steps)
    if not first:
        return {}
    max_round = max(first)
    winners: dict[int, int | None] = {}
    for r in range(1, max_round):
        if r not in first or r + 1 not in first:
            winners[r] = None
            continue
        before = first[r]
        after = first[r + 1]
        d0 = after[0] - before[0]
        d1 = after[1] - before[1]
        if d0 > 0 and d1 <= 0:
            winners[r] = 0
        elif d1 > 0 and d0 <= 0:
            winners[r] = 1
        else:
            winners[r] = None
    winners[max_round] = match_winner(rewards)
    return winners


def rounds_in_steps(steps: list) -> list[int]:
    values = set()
    for step in steps:
        for entry in step or []:
            cur = ((entry or {}).get("observation") or {}).get("current")
            if cur and cur.get("round") is not None:
                values.add(int(cur["round"]))
    return sorted(values)


def round_of_obs(obs: Mapping[str, Any]) -> int | None:
    return _round_of_obs(obs)
