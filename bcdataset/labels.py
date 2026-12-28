"""Hidden-state labels for the prediction heads.

Labels are derived from double-perspective replay evidence; they are never
fed into the model input.

* ``opp_hand``: the opponent's own observation at the same public state
  (in the matched frame their hand is visible).
* ``opp_prize`` / ``opp_deck``: reconstructed from each seat's own prize-take
  logs.  A seat's initial six prize cards are known only when all six prize
  card serials were eventually taken during the game; while the seat still has
  prizes, labels are masked unless that prize set is known.  An empty current
  prize set is exact even when the initial six cannot be reconstructed.  The
  deck is derived from the initial decklist minus visible cards, hand, and
  current prizes.
* ``opp_next_action_type``: the option type of the opponent's next decision.
* ``threat``: next-turn actual-KO proxy.  The label is 1 iff the active
  Pokemon present at the start of the opponent's next decision is in the
  player's discard at their next same-seat decision; otherwise 0.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping

from .replay import decks_of, iter_decisions, iter_decisions_with_zero_picks


def _ids(seq: Any) -> list[int]:
    return [int(c.get("id")) for c in (seq or []) if isinstance(c, Mapping) and c.get("id") is not None]


def _pokemon_signature(pokemon: Any) -> tuple:
    if not isinstance(pokemon, Mapping):
        return ()
    return (
        int(pokemon.get("id") or 0),
        int(pokemon.get("hp") or 0),
        int(pokemon.get("maxHp") or 0),
        tuple(sorted(_ids(pokemon.get("energyCards") or []))),
        tuple(sorted(_ids(pokemon.get("tools") or []))),
        tuple(sorted(_ids(pokemon.get("preEvolution") or []))),
        bool(pokemon.get("appearThisTurn")),
    )


def _player_signature(player: Any) -> tuple:
    if not isinstance(player, Mapping):
        return ()
    return (
        tuple(_pokemon_signature(p) for p in (player.get("active") or [])),
        tuple(_pokemon_signature(p) for p in (player.get("bench") or [])),
        tuple(sorted(_ids(player.get("discard") or []))),
        int(player.get("handCount") or 0),
        int(player.get("deckCount") or 0),
        len(player.get("prize") or []),
        bool(player.get("asleep")),
        bool(player.get("burned")),
        bool(player.get("poisoned")),
        bool(player.get("paralyzed")),
        bool(player.get("confused")),
    )


def simple_public_signature(cur: Mapping[str, Any]) -> tuple:
    """Cheap public board signature (the old double-view alignment key).

    Used only for hand labels because the two seats' observation streams are
    not always delivered at the same state.  The hand is adjusted to the
    acting view's public ``handCount`` with an UNK class (card id 0) when the
    snapshot differs.
    """
    out = []
    for k in (0, 1):
        player = (cur.get("players") or [{}])[k] or {}
        out.append(
            (
                tuple(_ids(player.get("active") or [])),
                tuple(_ids(player.get("bench") or [])),
                tuple(sorted(_ids(player.get("discard") or []))),
                len(player.get("prize") or []),
            )
        )
    return tuple(out)


def public_signature(cur: Mapping[str, Any]) -> tuple:
    """Hashable public state (used to align two seats' observations)."""
    return (
        int(cur.get("turn") or 0),
        tuple(
            _player_signature(p)
            for p in (cur.get("players") or [])
        ),
        tuple(
            (int(c.get("id") or 0), int(c.get("playerIndex") or 0))
            for c in (cur.get("stadium") or [])
            if isinstance(c, Mapping)
        ),
    )


def _visible_out_of_deck(cur: Mapping[str, Any], player_index: int) -> Counter:
    player = (cur.get("players") or [{}])[player_index] or {}
    seen: Counter = Counter()
    for pokemon in (player.get("active") or []) + (player.get("bench") or []):
        if not isinstance(pokemon, Mapping):
            continue
        if pokemon.get("id") is not None:
            seen[int(pokemon["id"])] += 1
        for card in (
            (pokemon.get("energyCards") or [])
            + (pokemon.get("tools") or [])
            + (pokemon.get("preEvolution") or [])
        ):
            if isinstance(card, Mapping) and card.get("id") is not None:
                seen[int(card["id"])] += 1
    for card in player.get("discard") or []:
        if isinstance(card, Mapping) and card.get("id") is not None:
            seen[int(card["id"])] += 1
    for card in cur.get("stadium") or []:
        if (
            isinstance(card, Mapping)
            and card.get("id") is not None
            and int(card.get("playerIndex") or 0) == player_index
        ):
            seen[int(card["id"])] += 1
    return seen


def _active_serial(cur: Mapping[str, Any], seat: int) -> int | None:
    try:
        active = (cur.get("players") or [])[seat].get("active") or []
        if active and active[0] is not None:
            serial = active[0].get("serial")
            return int(serial) if serial is not None else None
    except (IndexError, TypeError, KeyError):
        pass
    return None


def _discard_serials(cur: Mapping[str, Any], seat: int) -> set[int]:
    try:
        cards = (cur.get("players") or [])[seat].get("discard") or []
    except (IndexError, TypeError):
        return set()
    result: set[int] = set()
    for card in cards:
        if isinstance(card, Mapping) and card.get("serial") is not None:
            result.add(int(card["serial"]))
    return result


class EpisodeLabels:
    """Precomputed evidence and label extraction for one replay episode."""

    def __init__(
        self,
        replay: Mapping[str, Any],
        *,
        round_number: int | None = None,
        round_winner: int | None = None,
        include_zero_picks: bool = False,
    ):
        self.replay = replay
        self.steps = list(replay.get("steps") or [])
        self.round_number = round_number
        self.round_winner = round_winner
        if include_zero_picks:
            self._all_decisions = iter_decisions_with_zero_picks(self.steps)
        else:
            self._all_decisions = list(iter_decisions(self.steps))
        if round_number is None:
            self.decisions = self._all_decisions
        else:
            self.decisions = [
                item
                for item in self._all_decisions
                if int(((item[2].get("current") or {}).get("round")) or 0) == round_number
            ]
        self.decks = decks_of(self.steps)
        self.rewards = list(replay.get("rewards") or [])
        self._views: dict[int, dict[tuple, list[tuple[int, Mapping[str, Any]]]]] = {
            0: defaultdict(list),
            1: defaultdict(list),
        }
        self._simple_views: dict[int, dict[tuple, list[tuple[int, Mapping[str, Any]]]]] = {
            0: defaultdict(list),
            1: defaultdict(list),
        }
        self._build_views()
        self._prize_initial, self._prize_taken = self._build_prize_evidence()
        self._next_other = self._compute_next(False)
        self._next_same = self._compute_next(True)

    # ------------------------------------------------------------------
    # alignment / prize evidence
    # ------------------------------------------------------------------
    def _build_views(self) -> None:
        for t, step in enumerate(self.steps):
            for seat, entry in enumerate(step or []):
                if seat not in (0, 1):
                    continue
                cur = ((entry or {}).get("observation") or {}).get("current")
                if not cur:
                    continue
                if self.round_number is not None:
                    try:
                        if int(cur.get("round") or 0) != self.round_number:
                            continue
                    except (TypeError, ValueError):
                        continue
                self._views[seat][public_signature(cur)].append((t, cur))
                self._simple_views[seat][simple_public_signature(cur)].append((t, cur))

    def _build_prize_evidence(self):
        # Prize moves are visible only in the owner's own stream.  A repeated
        # observation repeats the same log, so deduplicate by
        # (serial, fromArea, toArea, cardId) keeping the earliest step.
        events: dict[int, dict[tuple[int, int, int, int], tuple[int, int]]] = {
            0: {},
            1: {},
        }
        for t, step in enumerate(self.steps):
            for seat, entry in enumerate(step or []):
                if seat not in (0, 1):
                    continue
                obs = (entry or {}).get("observation") or {}
                if self.round_number is not None:
                    cur = obs.get("current") or {}
                    try:
                        if int(cur.get("round") or 0) != self.round_number:
                            continue
                    except (TypeError, ValueError):
                        continue
                for log in obs.get("logs") or []:
                    if int(log.get("type") or -1) != 6:
                        continue
                    if int(log.get("playerIndex") if log.get("playerIndex") is not None else -1) != seat:
                        continue
                    from_area = int(log.get("fromArea") or 0)
                    to_area = int(log.get("toArea") or 0)
                    if from_area != 6 and to_area != 6:
                        continue
                    if log.get("serial") is None or log.get("cardId") is None:
                        continue
                    serial = int(log["serial"])
                    card_id = int(log["cardId"])
                    key = (serial, from_area, to_area, card_id)
                    old = events[seat].get(key)
                    if old is None or t < old[0]:
                        events[seat][key] = (t, card_id)

        initial: dict[int, dict[int, int] | None] = {0: None, 1: None}
        for seat in (0, 1):
            first: dict[int, tuple[int, int, int, int]] = {}
            for (serial, from_area, to_area, card_id), (t, _) in events[seat].items():
                old = first.get(serial)
                if old is None or t < old[0]:
                    first[serial] = (t, from_area, to_area, card_id)
            candidates = {
                serial: card_id
                for serial, (_, from_area, to_area, card_id) in first.items()
                if from_area == 6 and to_area != 6
            }
            if len(candidates) == 6:
                initial[seat] = candidates
        return initial, events

    def _nearest_view(self, seat: int, signature: tuple, target_t: int, window: int = 24):
        entries = self._views[seat].get(signature)
        if not entries:
            return None
        lo, hi = 0, len(entries)
        while lo < hi:
            mid = (lo + hi) // 2
            if entries[mid][0] < target_t:
                lo = mid + 1
            else:
                hi = mid
        candidates = []
        if lo > 0:
            candidates.append(entries[lo - 1])
        if lo < len(entries):
            candidates.append(entries[lo])
        candidates.sort(key=lambda item: (abs(item[0] - target_t), -item[0]))
        if not candidates:
            return None
        t, cur = candidates[0]
        if abs(t - target_t) > window:
            return None
        return t, cur

    def _compute_next(self, same: bool) -> list[int]:
        n = len(self.decisions)
        last = [-1, -1]
        result = [-1] * n
        for i in range(n - 1, -1, -1):
            seat = self.decisions[i][1]
            result[i] = last[seat] if same else last[1 - seat]
            last[seat] = i
        return result

    # ------------------------------------------------------------------
    # label helpers
    # ------------------------------------------------------------------
    def opponent_hand(self, decision_index: int):
        t, seat, obs, _ = self.decisions[decision_index]
        cur = obs.get("current") or {}
        signature = simple_public_signature(cur)
        entries = self._simple_views[1 - seat].get(signature) or []
        if not entries:
            return None
        players = cur.get("players") or []
        opp = 1 - seat
        if opp >= len(players):
            return None
        n_now = int(players[opp].get("handCount") or 0)
        best = None
        for t2, opp_cur in entries:
            if abs(t2 - t) > 24:
                continue
            opp_players = opp_cur.get("players") or []
            if opp >= len(opp_players):
                continue
            hand = opp_players[opp].get("hand")
            if not isinstance(hand, list):
                continue
            counts: Counter = Counter()
            for card in hand:
                if isinstance(card, Mapping) and card.get("id") is not None:
                    counts[int(card["id"])] += 1
            score = (abs(sum(counts.values()) - n_now), abs(t2 - t), -t2)
            if best is None or score < best[0]:
                best = (score, counts)
        if best is None:
            return None
        counts = best[1].copy()
        current_n = sum(counts.values())
        if current_n < n_now:
            counts[0] += n_now - current_n
        elif current_n > n_now:
            # Cards left the hand between the snapshot and this frame.  Drop
            # deterministic cards until the public handCount matches.
            drop = current_n - n_now
            for card_id in sorted(list(counts), reverse=True):
                if drop <= 0:
                    break
                take = min(counts[card_id], drop)
                counts[card_id] -= take
                drop -= take
            counts += Counter()
        return counts

    def prize_counts(self, seat: int, step: int, cur: Mapping[str, Any]):
        players = cur.get("players") or []
        if seat >= len(players):
            return None
        current_count = len(players[seat].get("prize") or [])
        if current_count == 0:
            return Counter()
        initial = self._prize_initial.get(seat)
        if initial is None:
            return None
        events = []
        for (serial, from_area, to_area, card_id), (t, _) in self._prize_taken.get(seat, {}).items():
            if t <= step:
                events.append((t, serial, from_area, to_area, card_id))
        events.sort()
        current = {serial: card_id for serial, card_id in initial.items()}
        for _, serial, from_area, to_area, card_id in events:
            if from_area == 6 and to_area != 6:
                if serial not in current:
                    return None
                current.pop(serial)
            elif to_area == 6 and from_area != 6:
                current[serial] = card_id
        counts: Counter = Counter(current.values())
        if sum(counts.values()) != current_count:
            return None
        return counts

    def deck_counts(
        self,
        seat: int,
        step: int,
        cur: Mapping[str, Any],
        hand: Counter | None,
    ):
        if hand is None or hand.get(0, 0) > 0:
            return None
        initial_ids = self.decks.get(seat)
        if not initial_ids or len(initial_ids) != 60:
            return None
        prizes = self.prize_counts(seat, step, cur)
        if prizes is None:
            return None
        initial = Counter(int(x) for x in initial_ids)
        visible = _visible_out_of_deck(cur, seat)
        used = visible + hand + prizes
        for card_id, count in used.items():
            if count > initial.get(card_id, 0):
                return None
        remaining = initial - used
        players = cur.get("players") or []
        if seat >= len(players):
            return None
        if sum(remaining.values()) != int(players[seat].get("deckCount") or 0):
            return None
        return remaining

    def next_action_type(self, decision_index: int) -> tuple[int | None, bool]:
        j = self._next_other[decision_index]
        if j < 0:
            return None, False
        _, _, obs, action = self.decisions[j]
        select = obs.get("select") or {}
        options = select.get("option") or []
        if not action or not isinstance(action[0], int):
            return None, False
        index = action[0]
        if index < 0 or index >= len(options):
            return None, False
        return int(options[index].get("type") or 0), True

    def threat_label(self, decision_index: int) -> tuple[float | None, bool]:
        """Next-turn actual-KO proxy (see module docstring)."""
        j = self._next_other[decision_index]
        if j < 0:
            return None, False
        # Next decision of the original perspective after the opponent's next
        # decision: the state after that opponent turn.
        k = self._next_other[j]
        if k < 0:
            return None, False
        _, seat, obs_j, _ = self.decisions[j]
        _, _, obs_k, _ = self.decisions[k]
        cur_j = obs_j.get("current") or {}
        cur_k = obs_k.get("current") or {}
        serial = _active_serial(cur_j, 1 - seat)
        if serial is None:
            return None, False
        # `seat` at j is the opponent; the labelled perspective is 1 - seat.
        target_seat = 1 - seat
        in_discard = serial in _discard_serials(cur_k, target_seat)
        return (1.0 if in_discard else 0.0), True

    def value(self, seat: int) -> tuple[float | None, bool]:
        if self.round_winner is not None:
            return (1.0 if seat == self.round_winner else -1.0), True
        if self.round_number is not None:
            return None, False
        if seat < 0 or seat >= len(self.rewards):
            return None, False
        raw = self.rewards[seat]
        if raw is None:
            return None, False
        try:
            reward = float(raw)
        except (TypeError, ValueError):
            return None, False
        return (1.0 if reward > 0 else -1.0), True

    def labels_for(self, decision_index: int) -> dict[str, Any]:
        t, seat, obs, action = self.decisions[decision_index]
        cur = obs.get("current") or {}
        hand = self.opponent_hand(decision_index)
        prize = self.prize_counts(1 - seat, t, cur)
        deck = self.deck_counts(1 - seat, t, cur, hand) if hand is not None else None
        next_type, next_ok = self.next_action_type(decision_index)
        threat, threat_ok = self.threat_label(decision_index)
        value, value_ok = self.value(seat)
        return {
            "opp_hand": hand,
            "opp_hand_mask": hand is not None,
            "opp_prize": prize,
            "opp_prize_mask": prize is not None,
            "opp_deck": deck,
            "opp_deck_mask": deck is not None,
            "next_action_type": next_type,
            "next_action_mask": next_ok,
            "threat": threat,
            "threat_mask": threat_ok,
            "value": value,
            "value_mask": value_ok,
            "action": list(action),
            "seat": seat,
            "step": t,
            "turn": int(cur.get("turn") or 0),
            "round": int(cur.get("round") or 0),
        }
