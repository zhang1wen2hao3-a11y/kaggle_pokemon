"""Replay decision/deck iteration semantics (copied from framework.replay).

The action at steps[t] answers the observation at steps[t-1] for the same
seat.  Keeping this function local avoids coupling the BC pipeline to the
reference project at import time.
"""

from __future__ import annotations


def decks_of(steps: list) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}

    def is_deck(action) -> bool:
        return (
            isinstance(action, list)
            and len(action) == 60
            and all(isinstance(x, int) for x in action)
        )

    n = len(steps or [])
    for t in range(n):
        for j, ent in enumerate(steps[t] or []):
            if not ent:
                continue
            if j not in out and is_deck(ent.get("action")):
                out[j] = list(ent["action"])
            if j in out or t + 1 >= n:
                continue
            if j >= len(steps[t + 1] or []):
                continue
            sel = (ent.get("observation") or {}).get("select")
            if sel is not None:
                continue
            nxt = (steps[t + 1][j] or {}).get("action")
            if is_deck(nxt):
                out[j] = list(nxt)
        if len(out) >= 2:
            break
    return out


def iter_decisions(steps: list):
    """Yield (obs_step, seat, observation, action) with action aligned to obs."""
    n = len(steps or [])
    for t in range(1, n):
        cur, prev = steps[t] or [], steps[t - 1] or []
        for j, ent in enumerate(cur):
            if not ent or j >= len(prev):
                continue
            action = ent.get("action")
            if not action:
                continue
            obs = (prev[j] or {}).get("observation") or {}
            if obs.get("select") is None:
                continue
            yield t - 1, j, obs, action


def _select_signature(select):
    if not isinstance(select, dict):
        return None
    return (
        select.get("type"),
        select.get("context"),
        select.get("minCount"),
        select.get("maxCount"),
        tuple(
            (
                int(o.get("type") or 0),
                o.get("area"),
                o.get("index"),
                o.get("playerIndex"),
                o.get("inPlayArea"),
                o.get("inPlayIndex"),
                o.get("attackId"),
                o.get("cardId"),
                o.get("energyIndex"),
            )
            for o in (select.get("option") or [])
        ),
    )


def iter_zero_pick_decisions(steps: list):
    """Yield decisions that submit an empty action (choose zero cards).

    The framework convention treats repeated empty-action observations as
    waiting.  A select with ``minCount == 0`` that disappears/changes without
    any non-empty action for that seat is nevertheless a real decision, and a
    policy must be able to represent it with STOP (or an empty pick list).
    """
    n = len(steps or [])
    state = {0: None, 1: None}
    start_step = {0: None, 1: None}
    start_obs = {0: None, 1: None}
    acted = {0: False, 1: False}
    for t in range(n):
        step = steps[t] or []
        for j in (0, 1):
            if j >= len(step):
                continue
            ent = step[j] or {}
            obs = (ent.get("observation") or {})
            select = obs.get("select")
            signature = _select_signature(select)
            action = ent.get("action")
            if signature != state[j]:
                # ``action`` at step t answers the previous observation, so it
                # can also be what resolved the select we are leaving now.
                resolved_by_action = bool(action) or acted[j]
                if (
                    state[j] is not None
                    and start_step[j] is not None
                    and (state[j][2] is not None and int(state[j][2]) == 0)
                    and not resolved_by_action
                ):
                    yield start_step[j], j, start_obs[j], []
                state[j] = signature
                start_step[j] = t
                start_obs[j] = obs
                acted[j] = False
            elif action:
                acted[j] = True


def iter_decisions_with_zero_picks(steps: list):
    """All decisions, including zero-pick decisions, ordered by obs step."""
    items = list(iter_decisions(steps))
    items.extend(iter_zero_pick_decisions(steps))
    items.sort(key=lambda item: (item[0], item[1]))
    return items
