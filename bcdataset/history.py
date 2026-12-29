"""Public-history tracker for opponent hand belief.

The tracker consumes only the acting player's observations (``obs``), never
``visualize`` or other oracle fields.  It turns the public log stream into:

* ``known_hand``: card serials that are publicly known to be in the opponent's
  hand;
* ``uncertain_hand``: candidate groups with lower/upper bounds on how many of
  their candidates remain in hand;
* ``returned_to_deck`` history (for both players);
* hand-count conflicts and optional action history.

The implementation follows the ``PublicHistoryTracker`` pseudocode used by the
BC auxiliary-materialization design.  It is intentionally independent of the
tokenizer; the materializer can snapshot ``summary()`` before each decision.

Implementation notes that extend the original pseudocode:

* ``max_remaining`` is allowed to grow back when the available hand capacity
  grows (hidden draws / freed hand slots).  Previous capacity is tracked in
  ``_group_caps``; a permanently decreasing max would make upper bounds
  unsound after handCount rises again.  This is a conservative relaxation: it
  does not yet distinguish groups that can only return via deck from groups
  whose cards left to e.g. DISCARD.
* Blind exits are processed sequentially.  Every ``MOVE_CARD_REVERSE`` from
  HAND reduces all uncertain groups that exist at that point, so groups created
  earlier in the same batch by ``_invalidate_card_kind`` or another reverse are
  covered too.
* Log-batch dedup handles exact batches, prefix extensions, and suffix/prefix
  overlaps of rolling windows.  A content overlap that cannot be explained by
  that boundary alignment is counted in ``content_overlap_count``; if any
  shared event is one of the tracker's identity/action log types it is also an
  ``ambiguous_overlap_count`` and sets ``history_trusted=False`` for the rest
  of the round.  Identity state is then cleared and only the public hand count
  is kept.  Ignored event types (TurnStart, DrawReverse, Shuffle, ...) never
  taint the tracker.  This is a conservative fallback; engine event ids/cursors
  would be more precise.
* ``max_public_hand <= 0`` means unlimited retention for ``public_to_hand``.
  Current ``known_hand`` / ``uncertain_hand`` state is never truncated.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Engine log / area constants (cg.api)
# ---------------------------------------------------------------------------

TURN_START = 2
TURN_END = 3
MOVE_CARD = 6
MOVE_CARD_REVERSE = 7
SWITCH = 8
CHANGE = 9
PLAY = 10
ATTACH = 11
EVOLVE = 12
DEVOLVE = 13
MOVE_ATTACHED = 14
ATTACK = 15

DECK = 1
HAND = 2
DISCARD = 3
ACTIVE = 4
BENCH = 5
PRIZE = 6
STADIUM = 7
ENERGY = 8
TOOL = 9
PRE_EVOLUTION = 10
PLAYER = 11
LOOKING = 12
DECK_BOTTOM = 14

DECK_AREAS = {DECK, DECK_BOTTOM}

_ACTION_HISTORY_TYPES = {
    SWITCH,
    CHANGE,
    PLAY,
    ATTACH,
    EVOLVE,
    DEVOLVE,
    MOVE_ATTACHED,
    ATTACK,
}

_ACTION_KINDS = {
    PLAY: "play",
    ATTACH: "attach",
    EVOLVE: "evolve",
    DEVOLVE: "devolve",
    MOVE_ATTACHED: "move_attached",
    ATTACK: "attack",
    SWITCH: "switch",
    CHANGE: "change",
}


def _freeze(value: Any):
    """Hashable/equality-stable representation of a JSON-like value."""
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _log_affects_history(
    log: Mapping[str, Any],
    you: int,
    opp: int,
    record_actions: bool,
) -> bool:
    """Whether this log would actually change the tracker's state/events.

    Mirrors :meth:`PublicHistoryTracker.update`; self actions and reverse/deck
    moves that the tracker ignores do not taint identity history.
    """
    log_type = _as_int(log.get("type"))
    if log_type is None:
        return False
    pidx = _as_int(log.get("playerIndex"))
    from_area = _as_int(log.get("fromArea"))
    to_area = _as_int(log.get("toArea"))
    card_id = _as_int(log.get("cardId"))
    serial = _as_int(log.get("serial"))

    if log_type in (MOVE_CARD, MOVE_CARD_REVERSE):
        # _record_deck_return runs for both seats before the opponent filter.
        if (
            pidx in (you, opp)
            and to_area in DECK_AREAS
            and from_area not in DECK_AREAS
            and from_area != LOOKING
        ):
            return True
        if pidx != opp:
            return False
        if log_type == MOVE_CARD:
            if to_area == HAND and card_id is not None and serial is not None:
                return True
            if from_area == HAND:
                return serial is not None or card_id is not None
            return False
        return from_area == HAND

    if log_type in (PLAY, ATTACH, EVOLVE):
        return pidx == opp

    if log_type == DEVOLVE:
        return pidx == opp

    if log_type in _ACTION_KINDS:
        return pidx == opp and record_actions

    return False


def _serial_visible_in_public_state(cur: Mapping[str, Any] | None, serial: int | None) -> bool:
    """True if ``serial`` is visible somewhere in the current public state.

    Used to reject stale rolling-window DEVOLVE events whose card has since
    moved to a public zone.  Hidden hands/deck/prize identities and visualize
    are never consulted.
    """
    if serial is None or not isinstance(cur, Mapping):
        return False

    def walk(value: Any) -> bool:
        if isinstance(value, Mapping):
            if _as_int(value.get("serial")) == serial:
                return True
            return any(walk(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return any(walk(v) for v in value)
        return False

    return walk(cur)


@dataclass
class HistoryEvent:
    kind: str
    owner: str = "opp"
    card_id: int | None = None
    serial: int | None = None
    target_card_id: int | None = None
    target_serial: int | None = None
    attack_id: int | None = None
    from_area: int | None = None
    to_area: int | None = None
    turn: int | None = None
    cleared: int = 0
    remaining: int | None = None
    hand_count: int | None = None
    group_id: int | None = None
    min_remaining: int | None = None
    max_remaining: int | None = None


@dataclass
class UncertainGroup:
    group_id: int
    candidates: dict[int, int] = field(default_factory=dict)
    min_remaining: int = 0
    max_remaining: int = 0
    created_turn: int | None = None


class PublicHistoryTracker:
    """Track public hand/deck history for one player's perspective."""

    def __init__(
        self,
        seat: int | None = None,
        max_events: int = 128,
        max_public_hand: int = 64,
        record_actions: bool = False,
        supporter_ids: set[int] | None = None,
    ):
        self.seat = seat
        self.max_events = int(max_events)
        self.max_public_hand = int(max_public_hand)
        self.record_actions = bool(record_actions)
        self.supporter_ids = set(supporter_ids or ())
        self._new_state()

    # ------------------------------------------------------------------
    # state / reset
    # ------------------------------------------------------------------
    def _new_state(self) -> None:
        self.you: int | None = None
        self.opp: int | None = None
        self.round: int | None = None
        self.turn: int | None = None
        self.hand_count: int | None = None
        self.known_hand: dict[int, int] = {}
        self.uncertain_hand: list[UncertainGroup] = []
        self._next_group_id = 1
        self._group_caps: dict[int, int] = {}
        self.ever_public_hand: dict[int, int] = {}
        self.public_to_hand: list[dict[str, Any]] = []
        self.events: deque[HistoryEvent] = deque(maxlen=self.max_events)
        self.played_counts: Counter[int] = Counter()
        self.action_history: deque[dict[str, Any]] = deque(maxlen=8)
        self.last_attacks: list[tuple[int, int | None]] = [(0, None), (0, None)]
        self.supporter_now: list[int] = [0, 0]
        self.supporter_prev: list[int] = [0, 0]
        self._hand_order: dict[int, int] = {}
        self._hand_seq = 0
        self._last_sig: Any = None
        self._last_logs_fp: tuple | None = None
        self.history_trusted = True
        self.content_overlap_count = 0
        self.ambiguous_overlap_count = 0
        self.history_untrusted_reason: str | None = None

    def reset(self) -> None:
        """Clear all per-round state; retain the frozen ``seat``."""
        self._new_state()

    def _clear_identity_state(self) -> None:
        """Drop identity-bearing history after an ambiguous log overlap."""
        self.known_hand.clear()
        self._hand_order.clear()
        self.uncertain_hand.clear()
        self._group_caps.clear()
        self.ever_public_hand.clear()
        self.public_to_hand.clear()
        self.played_counts.clear()
        self.events.clear()
        self.action_history.clear()
        self.last_attacks = [(0, None), (0, None)]
        self.supporter_now = [0, 0]
        self.supporter_prev = [0, 0]

    # ------------------------------------------------------------------
    # small state helpers
    # ------------------------------------------------------------------
    def _emit(self, kind: str, **kwargs) -> None:
        kwargs.setdefault("turn", self.turn)
        kwargs.setdefault("hand_count", self.hand_count)
        self.events.append(HistoryEvent(kind=kind, **kwargs))

    def _clamp_group(self, group: UncertainGroup) -> None:
        group.max_remaining = max(
            0, min(group.max_remaining, len(group.candidates))
        )
        group.min_remaining = max(0, min(group.min_remaining, group.max_remaining))

    def _pop_known_hand(self, serial: Any) -> bool:
        serial = _as_int(serial)
        if serial is None or serial not in self.known_hand:
            return False
        self.known_hand.pop(serial, None)
        self._hand_order.pop(serial, None)
        return True

    def _create_uncertain_group(
        self,
        cards: Mapping[int, int],
        min_remaining: int,
        max_remaining: int,
        hand_count: int | None,
        from_area: int | None = None,
        to_area: int | None = None,
    ) -> UncertainGroup | None:
        k = len(cards)
        min_r = max(0, min(int(min_remaining), k))
        max_r = max(0, min(int(max_remaining), k))
        min_r = min(min_r, max_r)
        if max_r <= 0:
            return None
        group = UncertainGroup(
            group_id=self._next_group_id,
            candidates=dict(cards),
            min_remaining=min_r,
            max_remaining=max_r,
            created_turn=self.turn,
        )
        self._next_group_id += 1
        self.uncertain_hand.append(group)
        self._group_caps.pop(group.group_id, None)
        self._emit(
            "hand_uncertain_created",
            owner="opp",
            cleared=k,
            hand_count=hand_count,
            group_id=group.group_id,
            min_remaining=min_r,
            max_remaining=max_r,
            from_area=from_area,
            to_area=to_area,
        )
        return group

    def _drop_group(self, group: UncertainGroup, hand_count: int | None = None) -> None:
        try:
            self.uncertain_hand.remove(group)
        except ValueError:
            return
        self._group_caps.pop(group.group_id, None)
        removed = len(group.candidates)
        if removed:
            self._emit(
                "hand_uncertain_dropped",
                owner="opp",
                cleared=removed,
                hand_count=self.hand_count if hand_count is None else hand_count,
                group_id=group.group_id,
                min_remaining=0,
                max_remaining=0,
            )

    def _remove_from_uncertain(
        self, serial: Any, *, decrement: bool = False
    ) -> int | None:
        """Remove a serial from an uncertain group (public reveal into hand)."""
        serial = _as_int(serial)
        if serial is None:
            return None
        for group in list(self.uncertain_hand):
            if serial not in group.candidates:
                continue
            card_id = group.candidates.pop(serial)
            if decrement:
                group.min_remaining = max(0, group.min_remaining - 1)
                group.max_remaining = max(0, group.max_remaining - 1)
            self._clamp_group(group)
            if group.max_remaining <= 0 or not group.candidates:
                self._drop_group(group)
            return card_id
        return None

    def _resolve_uncertain_serial(
        self,
        serial: Any,
        card_id: Any,
        from_area: int | None,
        to_area: int | None,
        *,
        decrement: bool = True,
    ) -> bool:
        serial = _as_int(serial)
        if serial is None:
            return False
        for group in list(self.uncertain_hand):
            if serial not in group.candidates:
                continue
            resolved_id = group.candidates.pop(serial)
            if decrement:
                group.min_remaining = max(0, group.min_remaining - 1)
                group.max_remaining = max(0, group.max_remaining - 1)
            self._clamp_group(group)
            self._emit(
                "hand_uncertain_resolved",
                owner="opp",
                card_id=resolved_id,
                serial=serial,
                remaining=len(group.candidates),
                hand_count=self.hand_count,
                group_id=group.group_id,
                min_remaining=group.min_remaining,
                max_remaining=group.max_remaining,
                from_area=from_area,
                to_area=to_area,
            )
            if group.max_remaining <= 0 or not group.candidates:
                self._drop_group(group)
            return True
        return False

    def _invalidate_card_kind(
        self,
        card_id: int,
        from_area: int | None,
        to_area: int | None,
    ) -> None:
        # A card of this kind left hand without a serial.  Existing uncertain
        # groups may have lost one of their candidates.
        for group in self.uncertain_hand:
            if card_id in group.candidates.values():
                group.min_remaining = max(0, group.min_remaining - 1)
                self._clamp_group(group)

        victims = {
            serial: cid
            for serial, cid in self.known_hand.items()
            if cid == card_id
        }
        if not victims:
            return
        for serial in victims:
            self.known_hand.pop(serial, None)
            self._hand_order.pop(serial, None)
        self._emit(
            "hand_invalidated",
            owner="opp",
            card_id=card_id,
            cleared=len(victims),
            from_area=from_area,
            to_area=to_area,
        )
        k = len(victims)
        min_r = max(0, k - 1)
        max_r = k if self.hand_count is None else min(k, self.hand_count)
        if max_r > 0:
            self._create_uncertain_group(
                victims,
                min_remaining=min_r,
                max_remaining=max_r,
                hand_count=self.hand_count,
                from_area=from_area,
                to_area=to_area,
            )

    def _add_public_to_hand(
        self,
        card_id: int,
        serial: int,
        from_area: int | None,
        to_area: int | None,
    ) -> None:
        if serial in self.known_hand:
            return
        self._remove_from_uncertain(serial, decrement=False)
        self.known_hand[serial] = card_id
        self.ever_public_hand[serial] = card_id
        self._hand_seq += 1
        self._hand_order[serial] = self._hand_seq
        entry = {
            "card_id": card_id,
            "serial": serial,
            "turn": self.turn,
            "from_area": from_area,
        }
        self.public_to_hand.append(entry)
        # A non-positive max_public_hand means "unlimited".
        if self.max_public_hand > 0 and len(self.public_to_hand) > self.max_public_hand:
            del self.public_to_hand[: -self.max_public_hand]
        self._emit(
            "public_to_hand",
            owner="opp",
            card_id=card_id,
            serial=serial,
            from_area=from_area,
            to_area=to_area,
        )

    # ------------------------------------------------------------------
    # log handling
    # ------------------------------------------------------------------
    def _record_deck_return(self, log: Mapping[str, Any], owner: str) -> None:
        log_type = _as_int(log.get("type"))
        from_area = _as_int(log.get("fromArea"))
        to_area = _as_int(log.get("toArea"))
        if to_area not in DECK_AREAS:
            return
        if from_area in DECK_AREAS:
            return
        if from_area == LOOKING:
            return
        if log_type == MOVE_CARD:
            card_id = _as_int(log.get("cardId"))
            if card_id is None:
                self._emit(
                    "returned_to_deck_blind",
                    owner=owner,
                    from_area=from_area,
                    to_area=to_area,
                )
            else:
                self._emit(
                    "returned_to_deck",
                    owner=owner,
                    card_id=card_id,
                    serial=_as_int(log.get("serial")),
                    from_area=from_area,
                    to_area=to_area,
                )
        elif log_type == MOVE_CARD_REVERSE:
            self._emit(
                "returned_to_deck_blind",
                owner=owner,
                from_area=from_area,
                to_area=to_area,
            )

    def _emit_action(self, log: Mapping[str, Any], kind: str) -> None:
        self._emit(
            kind,
            owner="opp",
            card_id=_as_int(log.get("cardId")),
            serial=_as_int(log.get("serial")),
            target_card_id=_as_int(
                log.get("cardIdTarget", log.get("cardIdAfter"))
            ),
            target_serial=_as_int(
                log.get("serialTarget", log.get("serialAfter"))
            ),
            attack_id=_as_int(log.get("attackId")),
            from_area=_as_int(log.get("fromArea")),
            to_area=_as_int(log.get("toArea")),
        )

    def _enforce_hand_count(self, cur: Mapping[str, Any]) -> None:
        players = cur.get("players") or []
        if self.opp is None or self.opp >= len(players):
            return
        raw = players[self.opp].get("handCount")
        h = _as_int(raw)
        if h is None:
            return
        self.hand_count = h

        if len(self.known_hand) > h:
            cards = dict(self.known_hand)
            k = len(cards)
            self.known_hand.clear()
            self._hand_order.clear()
            self._emit(
                "hand_count_conflict",
                owner="opp",
                cleared=k,
                hand_count=h,
            )
            max_r = min(k, h)
            if max_r > 0:
                self._create_uncertain_group(
                    cards,
                    min_remaining=0,
                    max_remaining=max_r,
                    hand_count=h,
                )

        available = max(0, h - len(self.known_hand))
        groups = list(self.uncertain_hand)
        if groups:
            mins = [group.min_remaining for group in groups]
            maxs = [group.max_remaining for group in groups]
            total_min = sum(mins)
            if total_min > available:
                # The lower bounds from different groups are inconsistent with
                # the public hand count.  Do not pick a victim by iteration
                # order.  Relax every lower bound to a deterministic,
                # capacity-safe value based on the other groups' upper bounds.
                self._emit(
                    "hand_count_conflict",
                    owner="opp",
                    cleared=0,
                    hand_count=h,
                    remaining=total_min - available,
                    min_remaining=total_min,
                    max_remaining=available,
                )
                total_max = sum(maxs)
                mins = [
                    min(old_min, max(0, available - (total_max - old_max)))
                    for old_min, old_max in zip(mins, maxs)
                ]
            total_min = sum(mins)
            drop = []
            for index, group in enumerate(groups):
                cap = max(0, available - (total_min - mins[index]))
                base_max = maxs[index]
                previous_cap = self._group_caps.get(group.group_id)
                if previous_cap is not None and cap > previous_cap:
                    # New hidden draws / freed slots can bring uncertain cards
                    # back into hand.  The old max is not a permanent upper
                    # bound once the hand has more room again.  A future
                    # refinement can restrict this growth to groups whose cards
                    # can re-enter hand via deck/prize without a public log.
                    base_max = min(
                        len(group.candidates),
                        base_max + (cap - previous_cap),
                    )
                new_max = min(base_max, len(group.candidates), cap)
                group.min_remaining = min(mins[index], new_max)
                group.max_remaining = new_max
                self._group_caps[group.group_id] = cap
                if group.max_remaining <= 0 or not group.candidates:
                    drop.append(group)
            for group in drop:
                self._drop_group(group, h)

    def update(self, obs: Mapping[str, Any]) -> bool:
        """Consume one observation; return False for stale/rejected frames."""
        cur = obs.get("current") if isinstance(obs, Mapping) else None
        if cur is None:
            return False
        logs = list(obs.get("logs") or [])
        sel = obs.get("select")

        your_index = _as_int(cur.get("yourIndex"))
        if (
            self.seat is not None
            and your_index is not None
            and your_index != self.seat
        ):
            return False

        round_id = _as_int(cur.get("round"))
        new_turn = _as_int(cur.get("turn"))
        reset = False
        if (
            self.round is not None
            and round_id is not None
            and round_id != self.round
        ):
            reset = True
        elif (
            self.turn is not None
            and new_turn is not None
            and new_turn < self.turn
        ):
            reset = True

        sig = (cur, sel, logs)
        if not reset and self._last_sig is not None and sig == self._last_sig:
            return False

        if reset:
            if self.seat is None:
                self.seat = self.you
            self.reset()

        self._last_sig = sig
        if round_id is not None:
            self.round = round_id
        self.turn = new_turn

        if your_index is not None:
            self.you = your_index
            self.opp = 1 - your_index
            if self.seat is None:
                self.seat = your_index

        if self.you is None or self.opp is None:
            return False

        logs_fp = tuple(_freeze(log) for log in logs)
        logs_to_process = logs
        if logs and self._last_logs_fp is not None:
            previous = self._last_logs_fp
            if logs_fp == previous:
                self._enforce_hand_count(cur)
                return True
            # Handle incremental batches and rolling windows: a suffix of the
            # previous non-empty batch may overlap a prefix of the new batch.
            overlap = 0
            for k in range(min(len(previous), len(logs_fp)), 0, -1):
                if previous[-k:] == logs_fp[:k]:
                    overlap = k
                    break
            logs_to_process = logs[overlap:]
            # A suffix/prefix overlap or a prefix extension is assumed to be a
            # rolling-window / incremental batch.  Any shared event in the
            # remaining suffix that cannot be explained by that boundary
            # alignment is ambiguous: we cannot tell whether it is an old
            # duplicate or a new same-content event.
            previous_set = set(previous)
            shared_logs = [
                log
                for log, fp in zip(logs_to_process, logs_fp[overlap:])
                if fp in previous_set
            ]
            if shared_logs:
                self.content_overlap_count += 1
                if any(
                    _log_affects_history(
                        log, self.you, self.opp, self.record_actions
                    )
                    for log in shared_logs
                ):
                    self.ambiguous_overlap_count += 1
                    if self.history_trusted:
                        self.history_trusted = False
                        self.history_untrusted_reason = "non_prefix_log_overlap"
                        self._clear_identity_state()
            if not logs_to_process:
                self._last_logs_fp = logs_fp
                self._enforce_hand_count(cur)
                return True
        if logs:
            self._last_logs_fp = logs_fp
        players = cur.get("players") or []
        if self.opp < len(players):
            h = _as_int(players[self.opp].get("handCount"))
            if h is not None:
                self.hand_count = h

        # Once the log stream is ambiguous, keep only the public hand count for
        # the rest of the round; do not consume further identity-bearing logs.
        if not self.history_trusted:
            logs_to_process = []

        for log in logs_to_process:
            log_type = _as_int(log.get("type"))
            if log_type is None:
                continue
            pidx = _as_int(log.get("playerIndex"))
            from_area = _as_int(log.get("fromArea"))
            to_area = _as_int(log.get("toArea"))
            card_id = _as_int(log.get("cardId"))
            serial = _as_int(log.get("serial"))

            if (
                log_type in (MOVE_CARD, MOVE_CARD_REVERSE)
                and pidx in (self.you, self.opp)
            ):
                owner = "opp" if pidx == self.opp else "self"
                self._record_deck_return(log, owner)

            if log_type == TURN_END and pidx in (0, 1):
                self.supporter_prev[pidx] = self.supporter_now[pidx]
                self.supporter_now[pidx] = 0
            elif (
                log_type == PLAY
                and pidx in (0, 1)
                and card_id in self.supporter_ids
            ):
                self.supporter_now[pidx] = card_id

            if pidx in (self.you, self.opp):
                if log_type == ATTACK:
                    attack_id = _as_int(log.get("attackId"))
                    if attack_id is not None:
                        self.last_attacks[pidx] = (attack_id, serial)
                if log_type in _ACTION_HISTORY_TYPES:
                    self.action_history.append(
                        {
                            "turn": self.turn,
                            "actor": "self" if pidx == self.you else "opp",
                            "type": log_type,
                            "card_id": card_id,
                            "attack_id": _as_int(log.get("attackId")),
                        }
                    )

            if pidx != self.opp:
                continue

            # If a log says a card that we still consider known-in-hand was
            # moved from a public board/discard area, the known entry is stale
            # (e.g. a repeated rolling-window DEVOLVE followed by earlier
            # board history).  Reconcile from the log sequence.
            if (
                log_type in (MOVE_CARD, MOVE_CARD_REVERSE)
                and serial is not None
                and from_area not in (None, HAND)
                and to_area != HAND
            ):
                self._pop_known_hand(serial)

            if log_type == MOVE_CARD:
                if to_area == HAND and card_id is not None and serial is not None:
                    self._add_public_to_hand(
                        card_id, serial, from_area, to_area
                    )
                elif from_area == HAND:
                    if serial is not None:
                        if self._pop_known_hand(serial):
                            if to_area not in DECK_AREAS:
                                self._emit(
                                    "hand_left",
                                    owner="opp",
                                    card_id=card_id,
                                    serial=serial,
                                    target_card_id=_as_int(
                                        log.get("cardIdTarget")
                                    ),
                                    target_serial=_as_int(
                                        log.get("serialTarget")
                                    ),
                                    from_area=from_area,
                                    to_area=to_area,
                                )
                        else:
                            self._resolve_uncertain_serial(
                                serial, card_id, from_area, to_area
                            )
                    elif card_id is not None:
                        self._invalidate_card_kind(
                            card_id, from_area, to_area
                        )
            elif log_type == MOVE_CARD_REVERSE:
                if from_area == HAND:
                    # This blind exit can hit any group that exists at this
                    # point, including groups created earlier in the same batch
                    # by _invalidate_card_kind or another reverse log.
                    for group in self.uncertain_hand:
                        group.min_remaining = max(0, group.min_remaining - 1)
                        self._clamp_group(group)
                    if self.known_hand:
                        cards = dict(self.known_hand)
                        k = len(cards)
                        self.known_hand.clear()
                        self._hand_order.clear()
                        self._emit(
                            "hand_invalidated",
                            owner="opp",
                            cleared=k,
                            from_area=from_area,
                            to_area=to_area,
                        )
                        min_r = max(0, k - 1)
                        max_r = (
                            k
                            if self.hand_count is None
                            else min(k, self.hand_count)
                        )
                        self._create_uncertain_group(
                            cards,
                            min_remaining=min_r,
                            max_remaining=max_r,
                            hand_count=self.hand_count,
                            from_area=from_area,
                            to_area=to_area,
                        )
            elif log_type in (PLAY, ATTACH, EVOLVE):
                action = _ACTION_KINDS[log_type]
                if self._pop_known_hand(serial):
                    self._emit(
                        "hand_left",
                        owner="opp",
                        card_id=card_id,
                        serial=serial,
                        target_card_id=_as_int(log.get("cardIdTarget")),
                        target_serial=_as_int(log.get("serialTarget")),
                        from_area=from_area,
                        to_area=to_area,
                    )
                elif serial is not None:
                    self._resolve_uncertain_serial(
                        serial, card_id, from_area, to_area
                    )
                elif card_id is not None:
                    self._invalidate_card_kind(
                        card_id, from_area, to_area
                    )
                if self.record_actions:
                    if action == "play" and card_id is not None:
                        self.played_counts[card_id] += 1
                    self._emit_action(log, action)
            elif log_type == DEVOLVE:
                if (
                    serial is not None
                    and card_id is not None
                    and not _serial_visible_in_public_state(cur, serial)
                ):
                    self._add_public_to_hand(
                        card_id, serial, from_area, HAND
                    )
                if self.record_actions:
                    self._emit_action(log, _ACTION_KINDS[log_type])
            elif log_type in _ACTION_KINDS:
                if self.record_actions:
                    self._emit_action(log, _ACTION_KINDS[log_type])

        self._enforce_hand_count(cur)
        return True

    # ------------------------------------------------------------------
    # summary
    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        known = sorted(
            self.known_hand.items(),
            key=lambda item: self._hand_order.get(item[0], 0),
        )
        uncertain_serials = {
            serial
            for group in self.uncertain_hand
            for serial in group.candidates
        }
        return {
            "seat": self.seat,
            "round": self.round,
            "turn": self.turn,
            "record_actions": self.record_actions,
            "history_trusted": self.history_trusted,
            "history_untrusted_reason": self.history_untrusted_reason,
            "content_overlap_count": self.content_overlap_count,
            "ambiguous_overlap_count": self.ambiguous_overlap_count,
            "opp_hand_count": self.hand_count,
            "known_hand": [
                {"card_id": card_id, "serial": serial}
                for serial, card_id in known
            ],
            "uncertain_hand": [
                {
                    "group_id": group.group_id,
                    "candidates": [
                        {"card_id": card_id, "serial": serial}
                        for serial, card_id in group.candidates.items()
                    ],
                    "min_remaining": group.min_remaining,
                    "max_remaining": group.max_remaining,
                }
                for group in self.uncertain_hand
            ],
            "public_to_hand": [
                {
                    "card_id": entry["card_id"],
                    "serial": entry["serial"],
                    "turn": entry["turn"],
                    "from_area": entry["from_area"],
                    "in_hand": entry["serial"] in self.known_hand,
                    "uncertain": entry["serial"] in uncertain_serials,
                }
                for entry in self.public_to_hand
            ],
            "played_counts": dict(self.played_counts),
            "action_history": list(self.action_history),
            "last_attacks": [
                {"attack_id": attack_id, "serial": serial}
                for attack_id, serial in self.last_attacks
            ],
            "supporter_now": list(self.supporter_now),
            "supporter_prev": list(self.supporter_prev),
            "events": [asdict(event) for event in self.events],
        }
