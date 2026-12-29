"""Public deck/prize/unseen-pool tracking for one player's perspective.

Ported from the old Dipam ``InfoTracker`` (without the effect tracker and
history list, which are handled elsewhere).  It only consumes public
observations/logs and the player's own decklist; hidden hands, deck order,
and visualize are never used.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

_MOVE_CARD = 6
_DRAW = 4
_DRAW_REVERSE = 5
_SHUFFLE = 0
_DEVOLVE = 13
_AREA_HAND = 2
_AREA_DECK = 1
_AREA_PRIZE = 6
_MAX_TOP = 3


def _visible_player_cards(player: Mapping[str, Any]) -> Counter:
    seen: Counter = Counter()
    for pokemon in (player.get("active") or []) + (player.get("bench") or []):
        if pokemon is None:
            continue
        seen[pokemon.get("id")] += 1
        for card in (
            (pokemon.get("energyCards") or [])
            + (pokemon.get("tools") or [])
            + (pokemon.get("preEvolution") or [])
        ):
            seen[card.get("id")] += 1
    for card in player.get("discard") or []:
        seen[card.get("id")] += 1
    for card in player.get("prize") or []:
        if isinstance(card, Mapping):
            seen[card.get("id")] += 1
    return seen


class DeckInfoTracker:
    def __init__(self, my_deck: list[int] | None = None):
        self.my_deck_list = list(my_deck) if my_deck is not None else None
        self.opp_known_deck: dict[int, int] = {}
        self.my_prize_known: Counter | None = None
        self.top_ids: list[int] = []
        self.top_turn: int | None = None
        self._last_obs: dict | None = None

    def _consume_logs(self, logs: list[Mapping[str, Any]], opp_index: int) -> None:
        for log in logs:
            if log.get("type") != _MOVE_CARD or log.get("playerIndex") != opp_index:
                continue
            serial, card_id = log.get("serial"), log.get("cardId")
            if serial is None or not card_id:
                continue
            to_area = log.get("toArea")
            from_area = log.get("fromArea")
            if to_area == _AREA_DECK:
                self.opp_known_deck[int(serial)] = int(card_id)
            elif from_area == _AREA_DECK:
                self.opp_known_deck.pop(int(serial), None)

    def _consume_top(
        self, logs: list[Mapping[str, Any]], you: int, turn: int | None
    ) -> None:
        top = self.top_ids
        for log in logs:
            if log.get("playerIndex") != you:
                continue
            log_type = log.get("type")
            card_id = log.get("cardId")
            from_area = log.get("fromArea")
            to_area = log.get("toArea")
            if log_type in (_MOVE_CARD, 7):
                if from_area == _AREA_DECK:
                    top.clear()
                    self.top_turn = None
                elif to_area == _AREA_DECK:
                    if log_type == 7 or card_id is None or int(card_id) <= 0:
                        top.clear()
                        self.top_turn = None
                    else:
                        top.insert(0, int(card_id))
                        self.top_turn = turn
                        del top[_MAX_TOP:]
            elif log_type == _DRAW:
                if top:
                    if (
                        card_id is not None
                        and int(card_id) > 0
                        and int(card_id) != top[0]
                    ):
                        top.clear()
                        self.top_turn = None
                    else:
                        top.pop(0)
                        if not top:
                            self.top_turn = None
            elif log_type in (_SHUFFLE, _DRAW_REVERSE, _DEVOLVE):
                top.clear()
                self.top_turn = None

    def _maintain_prize_knowledge(
        self, logs: list[Mapping[str, Any]], you: int
    ) -> None:
        if self.my_prize_known is None:
            return
        for log in logs:
            if log.get("playerIndex") != you:
                continue
            log_type = log.get("type")
            if (
                log_type == _MOVE_CARD
                and log.get("fromArea") == _AREA_PRIZE
                and log.get("cardId")
            ):
                self.my_prize_known[int(log["cardId"])] -= 1
                self.my_prize_known += Counter()
            elif log.get("toArea") == _AREA_PRIZE:
                if log_type == _MOVE_CARD and log.get("cardId"):
                    self.my_prize_known[int(log["cardId"])] += 1
                else:
                    self.my_prize_known = None
                    return

    def _learn_from_deck_reveal(self, obs: Mapping[str, Any], you: int) -> None:
        select = obs.get("select") or {}
        shown = select.get("deck")
        if not shown:
            return
        mine = [c for c in shown if c.get("playerIndex") == you]
        theirs = [c for c in shown if c.get("playerIndex") != you]
        for card in theirs:
            if card.get("serial") is not None:
                self.opp_known_deck[int(card["serial"])] = int(card["id"])
        me = (obs.get("current") or {}).get("players", [{}, {}])[you]
        if mine and len(mine) == me.get("deckCount"):
            if self.my_deck_list is None:
                return
            inferred = self.my_unseen() - Counter(int(c["id"]) for c in mine)
            n_down = sum(1 for card in (me.get("prize") or []) if card is None)
            if sum(inferred.values()) == n_down:
                self.my_prize_known = inferred

    def update(self, obs: Mapping[str, Any]) -> None:
        cur = obs.get("current")
        if not isinstance(cur, Mapping):
            return
        you = int(cur.get("yourIndex") or 0)
        logs = list(obs.get("logs") or [])
        self._consume_logs(logs, 1 - you)
        self._consume_top(logs, you, cur.get("turn"))
        self._maintain_prize_knowledge(logs, you)
        self._last_obs = dict(obs)
        self._learn_from_deck_reveal(obs, you)

    @property
    def obs(self) -> dict:
        return self._last_obs or {}

    def my_unseen(self) -> Counter:
        if self.my_deck_list is None or not self._last_obs:
            return Counter()
        cur = self._last_obs.get("current") or {}
        you = int(cur.get("yourIndex") or 0)
        players = cur.get("players") or [{}, {}]
        me = players[you]
        seen = _visible_player_cards(me)
        for card in me.get("hand") or []:
            if isinstance(card, Mapping):
                seen[card.get("id")] += 1
        for card in cur.get("stadium") or []:
            if card.get("playerIndex") == you:
                seen[card.get("id")] += 1
        unseen = Counter(self.my_deck_list) - seen
        effect = (self._last_obs.get("select") or {}).get("effect")
        if (
            effect
            and effect.get("playerIndex") == you
            and unseen.get(effect.get("id"), 0) > 0
            and not self._serial_visible(me, cur, effect.get("serial"))
        ):
            unseen[effect.get("id")] -= 1
            unseen += Counter()
        return unseen

    def _serial_visible(
        self, me: Mapping[str, Any], cur: Mapping[str, Any], serial: Any
    ) -> bool:
        if serial is None:
            return False
        for pokemon in (me.get("active") or []) + (me.get("bench") or []):
            if pokemon is None:
                continue
            if pokemon.get("serial") == serial:
                return True
            for card in (
                (pokemon.get("energyCards") or [])
                + (pokemon.get("tools") or [])
                + (pokemon.get("preEvolution") or [])
            ):
                if card.get("serial") == serial:
                    return True
        for card in (me.get("hand") or []) + (me.get("discard") or []):
            if card.get("serial") == serial:
                return True
        for card in cur.get("stadium") or []:
            if card.get("serial") == serial:
                return True
        return False

    def summary(self) -> dict[str, Any]:
        my_unseen = self.my_unseen() if self.my_deck_list is not None else Counter()
        if self.my_prize_known is not None:
            my_unseen = my_unseen - self.my_prize_known
        return {
            "my_unseen": dict(my_unseen),
            "my_prize_known": (
                dict(self.my_prize_known)
                if self.my_prize_known is not None
                else None
            ),
            "opp_revealed": dict(Counter(self.opp_known_deck.values())),
            "top_ids": list(self.top_ids),
            "top_turn": self.top_turn,
        }
