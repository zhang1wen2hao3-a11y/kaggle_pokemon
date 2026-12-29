"""Observation -> typed token batch for the CAT-PV model.

The tokenizer only reads legitimate observation fields.  Hidden labels are
computed separately from double-perspective replay evidence and are never
read here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from catpv.batch import TokenType
from catpv.config import DEFAULT_RELATION_TYPES

CACHE_DIM = 64
DYNAMIC_DIM = 128
CONTENT_DIM = 3 * CACHE_DIM + DYNAMIC_DIM  # card, source, effect, dynamic

# Area values from cg.api
DECK, HAND, DISCARD, ACTIVE, BENCH, PRIZE, STADIUM, ENERGY_AREA, TOOL_AREA = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
)
LOOKING = 12
LOG_ATTACK = 15

# OptionType values from cg.api
(
    OT_NUMBER,
    OT_YES,
    OT_NO,
    OT_CARD,
    OT_TOOL_CARD,
    OT_ENERGY_CARD,
    OT_ENERGY,
    OT_PLAY,
    OT_ATTACH,
    OT_EVOLVE,
    OT_ABILITY,
    OT_DISCARD,
    OT_RETREAT,
    OT_ATTACK,
    OT_END,
    OT_SKILL,
    OT_SPECIAL,
) = range(17)

MAX_STATE_TOKENS = 192
MAX_OPTIONS = 64

ROLE_NEUTRAL = 0
ROLE_MINE = 1
ROLE_OPP = 2
ROLE_OPTION = 3
ROLE_CONTEXT = 4

# Dynamic feature slots (shared across token kinds).
D_TURN = 0
D_TURN_ACTION = 1
D_ROUND = 2
D_YOUR_INDEX = 3
D_FIRST_PLAYER = 4
D_I_AM_FIRST = D_FIRST_PLAYER
D_MY_PRIZES = 5
D_OPP_PRIZES = 6
D_MY_DECK = 7
D_OPP_DECK = 8
D_MY_HAND = 9
D_OPP_HAND = 10
D_MY_BENCH = 11
D_OPP_BENCH = 12
D_BENCH_MAX = 13
D_STADIUM = 14
D_SELECT_TYPE = 15
D_SELECT_CONTEXT = 16
D_MIN_COUNT = 17
D_MAX_COUNT = 18
D_N_OPTIONS = 19
D_REMAIN_DAMAGE = 20
D_REMAIN_ENERGY = 21
D_LOOKING = 22
D_OWNER = 30
D_ZONE = 31
D_SLOT = 32
D_IS_ACTIVE = 33
D_HP = 34
D_MAX_HP = 35
D_DAMAGE = 36
D_ENERGY_COUNT = 37
D_TOOL_COUNT = 38
D_PRE_EVO_COUNT = 39
D_POISONED = 40
D_BURNED = 41
D_ASLEEP = 42
D_PARALYZED = 43
D_CONFUSED = 44
D_APPEAR_THIS_TURN = 45
D_ENTITY_COUNT = 46
D_HAS_EFFECT = 50
D_HAS_CONTEXT_CARD = 51
D_OPTION_TYPE = 20
D_OPTION_NUMBER = 21
D_OPTION_AREA = 22
D_OPTION_INDEX = 23
D_OPTION_PLAYER = 24
D_OPTION_COUNT = 25
D_IN_PLAY_AREA = 26
D_IN_PLAY_INDEX = 27
D_OPTION_ORDER = 28
D_SPECIAL_CONDITION = 29
D_ENERGY_INDEX = 30
D_TOOL_INDEX = 31
D_ATTACK_ID = 32
D_CARD_ID_PRESENT = 33

# Root/global action flags.  These slots are reused by option/entity tokens for
# other token-type-specific fields; root tokens previously left them at zero.
D_SUPPORTER_PLAYED = 23
D_STADIUM_PLAYED = 24
D_ENERGY_ATTACHED = 25
D_RETREATED = 26

# History-tracker features (free dynamic slots 47..49 and 52..63).
D_HISTORY_KIND = 47
D_HISTORY_HAND_COUNT = 48
D_HISTORY_KNOWN_COUNT = 49
D_HISTORY_UNKNOWN_COUNT = 52
D_HISTORY_MIN = 53
D_HISTORY_MAX = 54
D_HISTORY_COUNT = 55
D_HISTORY_DECK_RETURNS = 56
D_HISTORY_ACTION_COUNT = 57
D_HISTORY_EVENT_FROM = 58
D_HISTORY_EVENT_TO = 59
D_HISTORY_EVENT_OWNER = 60
D_HISTORY_EVENT_KIND = 61
D_HISTORY_FLAG = 62
D_HISTORY_TRUSTED = 63

# Extended root/combat/tracker features (64..127).
D_FIRST_DECIDED = 64
D_ACTOR_SEAT = 65
D_PARITY = 66
D_LAST_ATTACK_MY = 67
D_LAST_ATTACK_OPP = 68
D_SUPPORTER_MY = 69
D_SUPPORTER_OPP = 70
D_HIST_MY_ATTACK = 71
D_HIST_OPP_ATTACK = 72
D_HIST_MY_LAST_TYPE = 73
D_HIST_OPP_LAST_TYPE = 74
D_HIST_LAST_ACTOR = 75
D_HIST_TURN_GAP = 76
D_TOP_KNOWN = 77
D_TOP_IS_ATTACK = 78
D_TOP_AFFORDABLE = 79
D_TOP_SET_THIS_TURN = 80
D_MY_PRIZES_KNOWN = 81
D_MY_UNSEEN_COUNT = 82
D_OPP_REVEALED_COUNT = 83
D_MY_PRIZE_KNOWN_COUNT = 84
D_HP_FRAC = 85
D_WEAK_HIT = 86
D_RES_HIT = 87
D_RETREAT_OK = 88
D_ENERGY_TYPE_BASE = 89  # 89..100, 12 energy types
D_ATTACK_BASE = 101  # 101..112, top-4 * (affordable, damage, deficit)
D_TRACKER_COUNT = 113

MAX_HISTORY_KNOWN_CARDS = 16
MAX_HISTORY_GROUPS = 8
MAX_HISTORY_GROUP_CANDIDATES = 4
MAX_HISTORY_EVENTS = 8
MAX_MY_UNSEEN_CARDS = 24
MAX_MY_PRIZE_CARDS = 6
MAX_OPP_REVEALED_CARDS = 16

_HISTORY_TOKEN_NAMES = {
    int(TokenType.HISTORY_SUMMARY): "summary",
    int(TokenType.HISTORY_CARD): "card",
    int(TokenType.HISTORY_GROUP): "group",
    int(TokenType.HISTORY_EVENT): "event",
    int(TokenType.MY_UNSEEN): "my_unseen",
    int(TokenType.MY_PRIZE_KNOWN): "my_prize",
    int(TokenType.OPP_REVEALED): "opp_revealed",
}


@dataclass
class CardCache:
    card_ids: np.ndarray
    card_vecs: np.ndarray
    card_effect_vecs: np.ndarray
    card_skill_vecs: np.ndarray
    attack_ids: np.ndarray
    attack_vecs: np.ndarray
    card_energy_types: np.ndarray | None = None
    card_weakness: np.ndarray | None = None
    card_resistance: np.ndarray | None = None
    card_retreat: np.ndarray | None = None
    card_is_supporter: np.ndarray | None = None
    card_top_attack_ids: np.ndarray | None = None
    attack_costs: np.ndarray | None = None
    attack_damage: np.ndarray | None = None

    @classmethod
    def load(cls, path: str) -> "CardCache":
        data = np.load(path)
        optional = {
            name: (data[name] if name in data.files else None)
            for name in (
                "card_energy_types",
                "card_weakness",
                "card_resistance",
                "card_retreat",
                "card_is_supporter",
                "card_top_attack_ids",
                "attack_costs",
                "attack_damage",
            )
        }
        return cls(
            card_ids=data["card_ids"],
            card_vecs=data["card_vecs"],
            card_effect_vecs=data["card_effect_vecs"],
            card_skill_vecs=data["card_skill_vecs"],
            attack_ids=data["attack_ids"],
            attack_vecs=data["attack_vecs"],
            **optional,
        )

    def __post_init__(self) -> None:
        self._card = {
            int(cid): self.card_vecs[i] for i, cid in enumerate(self.card_ids)
        }
        self._effect = {
            int(cid): self.card_effect_vecs[i]
            for i, cid in enumerate(self.card_ids)
        }
        self._skill = {
            int(cid): self.card_skill_vecs[i]
            for i, cid in enumerate(self.card_ids)
        }
        self._attack = {
            int(aid): self.attack_vecs[i]
            for i, aid in enumerate(self.attack_ids)
        }
        self._card_index = {
            int(cid): i for i, cid in enumerate(self.card_ids)
        }
        self._attack_index = {
            int(aid): i for i, aid in enumerate(self.attack_ids)
        }
        self.zero = np.zeros(CACHE_DIM, dtype=np.float32)
        self.zero_cost = np.zeros(12, dtype=np.int32)

    def _card_scalar(self, array: np.ndarray | None, card_id: Any, default: int) -> int:
        if array is None:
            return default
        try:
            index = self._card_index.get(int(card_id or 0))
            if index is None or index >= len(array):
                return default
            return int(array[index])
        except (TypeError, ValueError):
            return default

    def card_energy_type(self, card_id: Any) -> int:
        return self._card_scalar(self.card_energy_types, card_id, -1)

    def weakness(self, card_id: Any) -> int:
        return self._card_scalar(self.card_weakness, card_id, -1)

    def resistance(self, card_id: Any) -> int:
        return self._card_scalar(self.card_resistance, card_id, -1)

    def retreat_cost(self, card_id: Any) -> int:
        return self._card_scalar(self.card_retreat, card_id, 0)

    def is_supporter(self, card_id: Any) -> bool:
        return self._card_scalar(self.card_is_supporter, card_id, 0) > 0

    def top_attack_ids(self, card_id: Any) -> list[int]:
        if self.card_top_attack_ids is None:
            return []
        try:
            index = self._card_index.get(int(card_id or 0))
            if index is None or index >= len(self.card_top_attack_ids):
                return []
            return [
                int(aid)
                for aid in self.card_top_attack_ids[index]
                if int(aid) > 0
            ]
        except (TypeError, ValueError):
            return []

    def attack_cost(self, attack_id: Any) -> np.ndarray:
        if self.attack_costs is None:
            return self.zero_cost
        try:
            index = self._attack_index.get(int(attack_id or 0))
            if index is None or index >= len(self.attack_costs):
                return self.zero_cost
            return self.attack_costs[index]
        except (TypeError, ValueError):
            return self.zero_cost

    def attack_damage_value(self, attack_id: Any) -> float:
        if self.attack_damage is None:
            return 0.0
        try:
            index = self._attack_index.get(int(attack_id or 0))
            if index is None or index >= len(self.attack_damage):
                return 0.0
            return float(self.attack_damage[index])
        except (TypeError, ValueError):
            return 0.0

    def card(self, card_id: Any) -> np.ndarray:
        try:
            return self._card.get(int(card_id or 0), self.zero)
        except (TypeError, ValueError):
            return self.zero

    def effect(self, card_id: Any) -> np.ndarray:
        try:
            return self._effect.get(int(card_id or 0), self.zero)
        except (TypeError, ValueError):
            return self.zero

    def skill(self, card_id: Any) -> np.ndarray:
        try:
            return self._skill.get(int(card_id or 0), self.zero)
        except (TypeError, ValueError):
            return self.zero

    def attack(self, attack_id: Any) -> np.ndarray:
        try:
            return self._attack.get(int(attack_id or 0), self.zero)
        except (TypeError, ValueError):
            return self.zero

    @property
    def supporter_ids(self) -> set[int]:
        if self.card_is_supporter is None:
            return set()
        return {
            int(cid)
            for cid, flag in zip(self.card_ids, self.card_is_supporter)
            if int(flag)
        }

    @property
    def has_combat_tables(self) -> bool:
        return (
            self.card_energy_types is not None
            and self.card_top_attack_ids is not None
            and self.attack_costs is not None
        )


def _dynamic() -> np.ndarray:
    return np.zeros(DYNAMIC_DIM, dtype=np.float32)


def _content(
    card: np.ndarray | None = None,
    source: np.ndarray | None = None,
    effect: np.ndarray | None = None,
    dynamic: np.ndarray | None = None,
) -> np.ndarray:
    vector = np.zeros(CONTENT_DIM, dtype=np.float32)
    if card is not None:
        vector[0:CACHE_DIM] = card
    if source is not None:
        vector[CACHE_DIM : 2 * CACHE_DIM] = source
    if effect is not None:
        vector[2 * CACHE_DIM : 3 * CACHE_DIM] = effect
    if dynamic is not None:
        vector[3 * CACHE_DIM :] = dynamic
    return vector


def _energy_deficit(cache: CardCache, attack_id: int, counts: np.ndarray, total: int) -> int:
    cost = cache.attack_cost(attack_id)
    used = 0
    typed_missing = 0
    for t in range(1, 12):
        need = int(cost[t])
        have = int(counts[t])
        used += min(need, have)
        typed_missing += max(0, need - have)
    tr_need = max(0, int(cost[5]) - int(counts[5])) + max(
        0, int(cost[7]) - int(counts[7])
    )
    tr_used = min(int(counts[11]), tr_need)
    typed_missing -= tr_used
    used += tr_used
    wild_used = min(int(counts[10]), typed_missing)
    typed_missing -= wild_used
    used += wild_used
    colorless_missing = max(0, int(cost[0]) - (total - used))
    return typed_missing + colorless_missing


def _add_pokemon_combat_features(
    dynamic: np.ndarray,
    *,
    cur: Mapping[str, Any],
    owner: int,
    pokemon: Mapping[str, Any],
    cache: CardCache,
) -> None:
    if not cache.has_combat_tables:
        return
    card_id = int(pokemon.get("id") or 0)
    hp = float(pokemon.get("hp") or 0)
    max_hp = float(pokemon.get("maxHp") or 0)
    dynamic[D_HP_FRAC] = hp / max_hp if max_hp else 0.0
    energy_counts = np.zeros(12, dtype=np.int32)
    energies = pokemon.get("energies") or []
    for energy in energies:
        try:
            e = int(energy)
        except (TypeError, ValueError):
            continue
        if 0 <= e < 12:
            energy_counts[e] += 1
    total_energy = int(energy_counts.sum())
    for t in range(12):
        dynamic[D_ENERGY_TYPE_BASE + t] = float(energy_counts[t]) / 3.0
    for k, attack_id in enumerate(cache.top_attack_ids(card_id)[:4]):
        deficit = _energy_deficit(cache, attack_id, energy_counts, total_energy)
        dynamic[D_ATTACK_BASE + 3 * k] = float(deficit == 0)
        dynamic[D_ATTACK_BASE + 3 * k + 1] = cache.attack_damage_value(attack_id) / 300.0
        dynamic[D_ATTACK_BASE + 3 * k + 2] = min(deficit, 3) / 3.0
    my_type = cache.card_energy_type(card_id)
    players = cur.get("players") or []
    opp_owner = 1 - owner
    opp_active = None
    if opp_owner < len(players):
        active = (players[opp_owner] or {}).get("active") or []
        opp_active = active[0] if active else None
    if opp_active and my_type >= 0:
        opp_id = int(opp_active.get("id") or 0)
        dynamic[D_WEAK_HIT] = float(cache.weakness(opp_id) == my_type)
        dynamic[D_RES_HIT] = float(cache.resistance(opp_id) == my_type)
    dynamic[D_RETREAT_OK] = float(total_energy >= cache.retreat_cost(card_id))


def _active_pokemon(cur: Mapping[str, Any], owner: int) -> Mapping[str, Any] | None:
    players = cur.get("players") or []
    if owner < 0 or owner >= len(players):
        return None
    active = (players[owner] or {}).get("active") or []
    if not active or not isinstance(active[0], Mapping):
        return None
    return active[0]


def _add_history_root_features(
    dynamic: np.ndarray,
    *,
    cur: Mapping[str, Any],
    history: Mapping[str, Any] | None,
    cache: CardCache,
    me: int,
) -> None:
    if not isinstance(history, Mapping):
        return
    opp = 1 - me
    last_attacks = history.get("last_attacks") or []
    if len(last_attacks) >= 2:
        for owner, slot in ((me, D_LAST_ATTACK_MY), (opp, D_LAST_ATTACK_OPP)):
            entry = last_attacks[owner]
            if not isinstance(entry, Mapping):
                continue
            active = _active_pokemon(cur, owner)
            active_serial = None if active is None else _history_int(active.get("serial"), -1)
            if active_serial != _history_int(entry.get("serial"), -1):
                continue
            attack_id = _history_int(entry.get("attack_id"))
            if attack_id:
                dynamic[slot] = attack_id / 2000.0
    supporter_now = history.get("supporter_now") or []
    supporter_prev = history.get("supporter_prev") or []
    if len(supporter_now) >= 2 and len(supporter_prev) >= 2:
        dynamic[D_SUPPORTER_MY] = _history_int(supporter_now[me]) / 1431.0
        dynamic[D_SUPPORTER_OPP] = _history_int(supporter_prev[opp]) / 1431.0

    action_history = history.get("action_history") or []
    if action_history:
        my_attacks = sum(
            1
            for event in action_history
            if event.get("actor") == "self" and event.get("type") == LOG_ATTACK
        )
        opp_attacks = sum(
            1
            for event in action_history
            if event.get("actor") == "opp" and event.get("type") == LOG_ATTACK
        )
        dynamic[D_HIST_MY_ATTACK] = my_attacks / 3.0
        dynamic[D_HIST_OPP_ATTACK] = opp_attacks / 3.0
        for actor, slot in (
            ("self", D_HIST_MY_LAST_TYPE),
            ("opp", D_HIST_OPP_LAST_TYPE),
        ):
            last_type = None
            for event in reversed(action_history):
                if event.get("actor") == actor:
                    last_type = event.get("type")
                    break
            if last_type is not None:
                dynamic[slot] = float(last_type) / 16.0
        dynamic[D_HIST_LAST_ACTOR] = (
            1.0 if action_history[-1].get("actor") == "self" else 0.0
        )
        last_turn = action_history[-1].get("turn")
        if last_turn is not None and cur.get("turn") is not None:
            dynamic[D_HIST_TURN_GAP] = max(
                0, int(cur.get("turn") or 0) - int(last_turn)
            ) / 10.0

    top_ids = history.get("top_ids") or []
    if top_ids:
        top_id = _history_int(top_ids[0])
        dynamic[D_TOP_KNOWN] = 1.0
        active = _active_pokemon(cur, me)
        if active is not None:
            energies = active.get("energies") or []
            energy_counts = np.zeros(12, dtype=np.int32)
            for energy in energies:
                e = _history_int(energy)
                if 0 <= e < 12:
                    energy_counts[e] += 1
            total = int(energy_counts.sum())
            attack_ids = cache.top_attack_ids(top_id)
            if attack_ids:
                dynamic[D_TOP_IS_ATTACK] = 1.0
                if any(
                    _energy_deficit(cache, attack_id, energy_counts, total) == 0
                    for attack_id in attack_ids
                ):
                    dynamic[D_TOP_AFFORDABLE] = 1.0
        dynamic[D_TOP_SET_THIS_TURN] = float(
            history.get("top_turn") == cur.get("turn")
        )

    my_prize_known = history.get("my_prize_known")
    if isinstance(my_prize_known, Mapping):
        dynamic[D_MY_PRIZES_KNOWN] = 1.0
        dynamic[D_MY_PRIZE_KNOWN_COUNT] = (
            sum(_history_int(v) for v in my_prize_known.values()) / 6.0
        )
    my_unseen = history.get("my_unseen")
    if isinstance(my_unseen, Mapping):
        dynamic[D_MY_UNSEEN_COUNT] = (
            sum(_history_int(v) for v in my_unseen.values()) / 60.0
        )
    opp_revealed = history.get("opp_revealed")
    if isinstance(opp_revealed, Mapping):
        dynamic[D_OPP_REVEALED_COUNT] = (
            sum(_history_int(v) for v in opp_revealed.values()) / 60.0
        )


def _add_root_features(dynamic: np.ndarray, cur: Mapping[str, Any], sel: Mapping[str, Any]) -> None:
    players = cur.get("players") or [{}, {}]
    me = int(cur.get("yourIndex") or 0)
    mine = players[me] if len(players) > me else {}
    opp = players[1 - me] if len(players) > 1 - me else {}
    turn_value = int(cur.get("turn") or 0)
    first_value = cur.get("firstPlayer")
    try:
        first = int(first_value) if first_value is not None else -1
    except (TypeError, ValueError):
        first = -1
    dynamic[D_TURN] = float(turn_value) / 30.0
    dynamic[D_TURN_ACTION] = float(cur.get("turnActionCount") or 0) / 20.0
    dynamic[D_ROUND] = float(cur.get("round") or 0) / 20.0
    dynamic[D_YOUR_INDEX] = float(me)
    # D_FIRST_PLAYER is retained as the legacy slot name, but now means
    # "am I the first player"; undecided (-1) is not first.
    dynamic[D_FIRST_PLAYER] = float(first != -1 and first == me)
    dynamic[D_FIRST_DECIDED] = float(first != -1)
    dynamic[D_ACTOR_SEAT] = 0.0 if first == -1 else float(first != me)
    dynamic[D_PARITY] = float(turn_value % 2)
    dynamic[D_MY_PRIZES] = len(mine.get("prize") or []) / 6.0
    dynamic[D_OPP_PRIZES] = len(opp.get("prize") or []) / 6.0
    dynamic[D_MY_DECK] = float(mine.get("deckCount") or 0) / 60.0
    dynamic[D_OPP_DECK] = float(opp.get("deckCount") or 0) / 60.0
    dynamic[D_MY_HAND] = float(mine.get("handCount") or 0) / 20.0
    dynamic[D_OPP_HAND] = float(opp.get("handCount") or 0) / 20.0
    dynamic[D_MY_BENCH] = len(mine.get("bench") or []) / 5.0
    dynamic[D_OPP_BENCH] = len(opp.get("bench") or []) / 5.0
    dynamic[D_BENCH_MAX] = float(mine.get("benchMax") or 0) / 8.0
    dynamic[D_STADIUM] = len(cur.get("stadium") or []) / 2.0
    dynamic[D_SUPPORTER_PLAYED] = float(bool(cur.get("supporterPlayed")))
    dynamic[D_STADIUM_PLAYED] = float(bool(cur.get("stadiumPlayed")))
    dynamic[D_ENERGY_ATTACHED] = float(bool(cur.get("energyAttached")))
    dynamic[D_RETREATED] = float(bool(cur.get("retreated")))
    dynamic[D_SELECT_TYPE] = float(sel.get("type") or 0) / 10.0
    dynamic[D_SELECT_CONTEXT] = float(sel.get("context") or 0) / 50.0
    dynamic[D_MIN_COUNT] = float(sel.get("minCount") or 0) / 10.0
    dynamic[D_MAX_COUNT] = float(sel.get("maxCount") or 0) / 10.0
    dynamic[D_N_OPTIONS] = len(sel.get("option") or []) / 64.0
    dynamic[D_REMAIN_DAMAGE] = float(sel.get("remainDamageCounter") or 0) / 20.0
    dynamic[D_REMAIN_ENERGY] = float(sel.get("remainEnergyCost") or 0) / 10.0
    dynamic[D_LOOKING] = len(cur.get("looking") or []) / 10.0


def _entity_dynamic(
    *,
    cur: Mapping[str, Any],
    owner: int,
    zone: int,
    slot: int,
    pokemon: Mapping[str, Any] | None = None,
    count: int = 1,
    active: bool = False,
) -> np.ndarray:
    dynamic = _dynamic()
    _add_root_features(dynamic, cur, {})
    dynamic[D_OWNER] = float(owner)
    dynamic[D_ZONE] = float(zone) / 12.0
    dynamic[D_SLOT] = float(slot) / 5.0
    dynamic[D_IS_ACTIVE] = float(active)
    dynamic[D_ENTITY_COUNT] = float(count) / 10.0
    if pokemon:
        dynamic[D_HP] = float(pokemon.get("hp") or 0) / 400.0
        dynamic[D_MAX_HP] = float(pokemon.get("maxHp") or 0) / 400.0
        dynamic[D_DAMAGE] = max(
            0.0, float(pokemon.get("maxHp") or 0) - float(pokemon.get("hp") or 0)
        ) / 400.0
        dynamic[D_ENERGY_COUNT] = len(pokemon.get("energyCards") or []) / 20.0
        dynamic[D_TOOL_COUNT] = len(pokemon.get("tools") or []) / 5.0
        dynamic[D_PRE_EVO_COUNT] = len(pokemon.get("preEvolution") or []) / 5.0
        dynamic[D_POISONED] = float(bool(pokemon.get("poisoned")))
        dynamic[D_BURNED] = float(bool(pokemon.get("burned")))
        dynamic[D_ASLEEP] = float(bool(pokemon.get("asleep")))
        dynamic[D_PARALYZED] = float(bool(pokemon.get("paralyzed")))
        dynamic[D_CONFUSED] = float(bool(pokemon.get("confused")))
        dynamic[D_APPEAR_THIS_TURN] = float(bool(pokemon.get("appearThisTurn")))
    else:
        # Status flags for non-Pokemon zones are read from the owning player
        # only when we have a player object; leave zero for hand/discard.
        pass
    return dynamic


def _zone_card(
    cur: Mapping[str, Any],
    sel: Mapping[str, Any],
    player: int,
    zone: Any,
    index: Any,
) -> Mapping[str, Any] | None:
    """Return the card object at (player, zone, index) if it is visible."""
    if index is None:
        return None
    try:
        index = int(index)
        if index < 0:
            return None
        if zone == HAND:
            cards = cur["players"][player].get("hand") or []
        elif zone == DISCARD:
            cards = cur["players"][player].get("discard") or []
        elif zone == DECK:
            cards = sel.get("deck") or []
        elif zone == LOOKING:
            cards = cur.get("looking") or []
        elif zone == ACTIVE:
            cards = cur["players"][player].get("active") or []
        elif zone == BENCH:
            cards = cur["players"][player].get("bench") or []
        elif zone == PRIZE:
            cards = cur["players"][player].get("prize") or []
        elif zone == STADIUM:
            cards = cur.get("stadium") or []
        else:
            return None
        card = cards[index] if 0 <= index < len(cards) else None
        return card if isinstance(card, Mapping) else None
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def _card_id(card: Mapping[str, Any] | None) -> int:
    if not card:
        return 0
    try:
        return int(card.get("id") or 0)
    except (TypeError, ValueError):
        return 0


def _attachment_dynamic(
    *, cur: Mapping[str, Any], owner: int, host_zone: int, host_slot: int
) -> np.ndarray:
    dynamic = _dynamic()
    _add_root_features(dynamic, cur, {})
    dynamic[D_OWNER] = float(owner)
    dynamic[D_ZONE] = float(host_zone) / 12.0
    dynamic[D_SLOT] = float(host_slot) / 5.0
    return dynamic


def _context_dynamic(cur: Mapping[str, Any], sel: Mapping[str, Any]) -> np.ndarray:
    dynamic = _dynamic()
    _add_root_features(dynamic, cur, sel)
    dynamic[D_HAS_EFFECT] = float(bool(sel.get("effect")))
    dynamic[D_HAS_CONTEXT_CARD] = float(bool(sel.get("contextCard")))
    return dynamic


def _option_dynamic(
    cur: Mapping[str, Any], sel: Mapping[str, Any], option: Mapping[str, Any], order: int
) -> np.ndarray:
    dynamic = _dynamic()
    _add_root_features(dynamic, cur, sel)
    dynamic[D_OPTION_TYPE] = float(option.get("type") or 0) / 17.0
    dynamic[D_OPTION_NUMBER] = float(option.get("number") or 0) / 30.0
    dynamic[D_OPTION_AREA] = float(option.get("area") or 0) / 12.0
    dynamic[D_OPTION_INDEX] = float(option.get("index") or 0) / 10.0
    dynamic[D_OPTION_PLAYER] = float(option.get("playerIndex") if option.get("playerIndex") is not None else 2)
    dynamic[D_OPTION_COUNT] = float(option.get("count") or 0) / 5.0
    dynamic[D_IN_PLAY_AREA] = float(option.get("inPlayArea") or 0) / 12.0
    dynamic[D_IN_PLAY_INDEX] = float(option.get("inPlayIndex") or 0) / 5.0
    dynamic[D_OPTION_ORDER] = float(order) / 64.0
    dynamic[D_SPECIAL_CONDITION] = float(option.get("specialConditionType") or 0) / 5.0
    dynamic[D_ENERGY_INDEX] = float(option.get("energyIndex") or 0) / 5.0
    dynamic[D_TOOL_INDEX] = float(option.get("toolIndex") or 0) / 5.0
    dynamic[D_ATTACK_ID] = float(option.get("attackId") or 0) / 2000.0
    dynamic[D_CARD_ID_PRESENT] = float(bool(option.get("cardId")))
    return dynamic


def _resolve_card(
    cur: Mapping[str, Any], sel: Mapping[str, Any], seat: int, option: Mapping[str, Any]
) -> int:
    """Resolve the card identity an option refers to, using visible zones."""
    option_type = int(option.get("type") or 0)
    area = option.get("area")
    index = option.get("index")
    pidx = option.get("playerIndex")
    pidx = seat if pidx is None else int(pidx)
    card_id = option.get("cardId")

    if option_type == OT_ATTACK:
        return _card_id(_zone_card(cur, sel, seat, ACTIVE, 0))
    if option_type == OT_SKILL:
        if card_id:
            return int(card_id)
        return _card_id(_zone_card(cur, sel, seat, ACTIVE, 0))
    if option_type == OT_PLAY:
        return _card_id(_zone_card(cur, sel, seat, HAND, index))
    if option_type in (OT_ATTACH, OT_EVOLVE):
        return _card_id(_zone_card(cur, sel, seat, area, index))
    if option_type == OT_ABILITY:
        if card_id:
            return int(card_id)
        return _card_id(_zone_card(cur, sel, pidx, area, index))
    if option_type in (OT_CARD, OT_DISCARD):
        if card_id:
            return int(card_id)
        return _card_id(_zone_card(cur, sel, pidx, area, index))
    if option_type in (OT_TOOL_CARD, OT_ENERGY_CARD, OT_ENERGY):
        if card_id:
            return int(card_id)
        # area/index identify the attached Pokemon; the option itself points at
        # one of its tools/energy cards.
        host = _zone_card(cur, sel, pidx, area, index)
        if not host:
            return 0
        if option_type == OT_TOOL_CARD:
            cards = host.get("tools") or []
            sub = option.get("toolIndex")
        else:
            cards = host.get("energyCards") or []
            sub = option.get("energyIndex")
        if sub is None:
            return 0
        try:
            sub = int(sub)
        except (TypeError, ValueError):
            return 0
        if 0 <= sub < len(cards) and isinstance(cards[sub], Mapping):
            return _card_id(cards[sub])
        return 0
    return int(card_id) if card_id else 0


def _find_serial_handle(
    cur: Mapping[str, Any],
    sel: Mapping[str, Any],
    seat: int,
    serial: Any,
) -> tuple[int, int, int] | None:
    """Locate a card serial in visible zones for SKILL options."""
    if serial is None:
        return None
    try:
        serial = int(serial)
    except (TypeError, ValueError):
        return None

    def matches(card: Any) -> bool:
        return (
            isinstance(card, Mapping)
            and card.get("serial") is not None
            and int(card.get("serial") or 0) == serial
        )

    players = cur.get("players") or []
    for owner in (seat, 1 - seat):
        if owner >= len(players):
            continue
        player = players[owner] or {}
        for zone, key in ((ACTIVE, "active"), (BENCH, "bench")):
            for i, pokemon in enumerate(player.get(key) or []):
                if matches(pokemon):
                    return (owner, zone, i)
        for i, card in enumerate(player.get("hand") or []):
            if matches(card):
                return (owner, HAND, i)
        for i, card in enumerate(player.get("discard") or []):
            if matches(card):
                return (owner, DISCARD, i)
        for i, card in enumerate(player.get("prize") or []):
            if matches(card):
                return (owner, PRIZE, i)
    for i, card in enumerate(cur.get("stadium") or []):
        if matches(card):
            return (STADIUM, i)
    for i, card in enumerate(cur.get("looking") or []):
        if matches(card):
            return (seat, LOOKING, i)
    for i, card in enumerate(sel.get("deck") or []):
        if matches(card):
            return (seat, DECK, i)
    return None


def _target_handle(
    cur: Mapping[str, Any],
    sel: Mapping[str, Any],
    seat: int,
    option: Mapping[str, Any],
) -> tuple[int, int, int] | None:
    option_type = int(option.get("type") or 0)
    area = option.get("area")
    index = option.get("index")
    pidx = option.get("playerIndex")
    pidx = seat if pidx is None else int(pidx)
    if option_type in (OT_CARD, OT_DISCARD, OT_ABILITY):
        if index is not None and area in (
            HAND,
            ACTIVE,
            BENCH,
            STADIUM,
            DISCARD,
            DECK,
            PRIZE,
            LOOKING,
        ):
            if area == STADIUM:
                return (STADIUM, int(index))
            return (pidx, int(area), int(index))
    if option_type == OT_PLAY:
        if index is not None:
            return (seat, HAND, int(index))
    if option_type in (OT_ATTACH, OT_EVOLVE, OT_TOOL_CARD, OT_ENERGY_CARD, OT_ENERGY):
        if option.get("inPlayArea") is not None and option.get("inPlayIndex") is not None:
            return (pidx, int(option["inPlayArea"]), int(option["inPlayIndex"]))
        if area in (ACTIVE, BENCH) and index is not None:
            return (pidx, int(area), int(index))
    if option_type == OT_ATTACK:
        return (1 - seat, ACTIVE, 0)
    if option_type == OT_RETREAT:
        return (seat, ACTIVE, 0)
    if option_type == OT_SKILL:
        return _find_serial_handle(cur, sel, seat, option.get("serial"))
    return None


def _add_state_token(
    tokens: list[dict[str, Any]],
    *,
    token_type: int,
    role: int,
    content: np.ndarray,
    priority: int,
    handle: tuple[int, ...] | None = None,
    host_handle: tuple[int, int, int] | None = None,
    relation: str | None = None,
    aliases: list[tuple[int, ...]] | None = None,
) -> None:
    tokens.append(
        {
            "type": int(token_type),
            "role": int(role),
            "content": content,
            "priority": priority,
            "handle": handle,
            "host_handle": host_handle,
            "relation": relation,
            "aliases": list(aliases or []),
        }
    )


def _add_collapsed_cards(
    tokens: list[dict[str, Any]],
    *,
    cur: Mapping[str, Any],
    cards: list[Any],
    owner: int,
    zone: int,
    cache: CardCache,
    priority: int,
) -> None:
    counts = Counter(
        int(card.get("id") or 0)
        for card in (cards or [])
        if isinstance(card, Mapping) and card.get("id") is not None
    )
    indices_by_card: dict[int, list[int]] = {}
    for index, card in enumerate(cards or []):
        if isinstance(card, Mapping) and card.get("id") is not None:
            indices_by_card.setdefault(int(card["id"]), []).append(index)
    for card_id, count in counts.items():
        dynamic = _entity_dynamic(
            cur=cur, owner=owner, zone=zone, slot=0, count=count
        )
        _add_state_token(
            tokens,
            token_type=TokenType.ENTITY,
            role=ROLE_MINE if owner == int(cur.get("yourIndex") or 0) else ROLE_OPP,
            content=_content(cache.card(card_id), dynamic=dynamic),
            priority=priority,
            aliases=[(owner, zone, i) for i in indices_by_card.get(card_id, [])],
        )


def _history_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


# Events that carry incremental temporal information.  Internal group
# lifecycle events (hand_uncertain_created/resolved/dropped) and hand-count
# conflicts are tracker audit records already represented by
# HISTORY_GROUP/CARD/SUMMARY and are not tokens.
_HISTORY_EVENT_KIND = {
    "returned_to_deck": 1,
    "returned_to_deck_blind": 2,
    "hand_invalidated": 3,
    "public_to_hand": 5,
    "hand_left": 6,
    "play": 10,
    "attach": 11,
    "evolve": 12,
    "devolve": 13,
    "move_attached": 14,
    "attack": 15,
    "switch": 16,
    "change": 17,
}


def _add_deck_info_tokens(
    tokens: list[dict[str, Any]],
    history: Mapping[str, Any] | None,
    cache: CardCache,
) -> dict[str, int]:
    if not isinstance(history, Mapping):
        return {
            "my_unseen_before": 0,
            "my_unseen_kept": 0,
            "my_unseen_dropped": 0,
            "my_prize_before": 0,
            "my_prize_kept": 0,
            "my_prize_dropped": 0,
            "opp_revealed_before": 0,
            "opp_revealed_kept": 0,
            "opp_revealed_dropped": 0,
        }
    specs = (
        ("my_unseen", TokenType.MY_UNSEEN, MAX_MY_UNSEEN_CARDS, ROLE_MINE, 4),
        ("my_prize_known", TokenType.MY_PRIZE_KNOWN, MAX_MY_PRIZE_CARDS, ROLE_MINE, 3),
        ("opp_revealed", TokenType.OPP_REVEALED, MAX_OPP_REVEALED_CARDS, ROLE_OPP, 4),
    )
    stats: dict[str, int] = {}
    for key, token_type, limit, role, priority in specs:
        raw = history.get(key)
        items: list[tuple[int, int]] = []
        if isinstance(raw, Mapping):
            for card_id, count in raw.items():
                items.append((_history_int(card_id), _history_int(count)))
        items = [(cid, count) for cid, count in items if cid > 0 and count > 0]
        items.sort(key=lambda item: item[0])
        kept = items[:limit]
        prefix = {
            "my_unseen": "my_unseen",
            "my_prize_known": "my_prize",
            "opp_revealed": "opp_revealed",
        }[key]
        stats[f"{prefix}_before"] = len(items)
        stats[f"{prefix}_kept"] = len(kept)
        stats[f"{prefix}_dropped"] = len(items) - len(kept)
        for card_id, count in kept:
            dynamic = _dynamic()
            dynamic[D_TRACKER_COUNT] = min(float(count), 10.0) / 10.0
            _add_state_token(
                tokens,
                token_type=token_type,
                role=role,
                content=_content(cache.card(card_id), dynamic=dynamic),
                priority=priority,
            )
    return stats


def _add_history_tokens(
    tokens: list[dict[str, Any]],
    history: Mapping[str, Any] | None,
    cache: CardCache,
) -> dict[str, int]:
    """Encode a PublicHistoryTracker snapshot as additional state tokens.

    The snapshot is produced outside the tokenizer from public observations.
    History tokens are ordinary non-option tokens, so they participate in the
    JointEncoder and the pooled state used by the prediction heads.
    """
    if not isinstance(history, Mapping):
        return {
            "known_before": 0,
            "known_kept": 0,
            "known_dropped": 0,
            "groups_before": 0,
            "groups_kept": 0,
            "groups_dropped": 0,
            "candidates_before": 0,
            "candidates_kept": 0,
            "candidates_dropped": 0,
            "candidate_groups_capped": 0,
            "candidate_over_per_group_cap": 0,
            "events_before": 0,
            "events_kept": 0,
            "events_dropped": 0,
        }

    trusted = bool(history.get("history_trusted", True))
    known = history.get("known_hand") or []
    groups = history.get("uncertain_hand") or []
    events = history.get("events") or []
    hand_count_raw = history.get("opp_hand_count")
    hand_count = _history_int(hand_count_raw, 0) if hand_count_raw is not None else 0
    if not trusted:
        # Do not encode identity-bearing history from an untrusted tracker.
        # The current public hand count is still safe to expose.
        known = []
        groups = []
        events = []
    known_count = len(known)
    unknown_count = max(0, hand_count - known_count) if hand_count_raw is not None else 0
    min_sum = sum(_history_int(group.get("min_remaining")) for group in groups)
    max_sum = sum(_history_int(group.get("max_remaining")) for group in groups)
    deck_returns = sum(
        1
        for event in events
        if isinstance(event, Mapping)
        and event.get("kind") in ("returned_to_deck", "returned_to_deck_blind")
    )
    played_counts = (history.get("played_counts") or {}) if trusted else {}
    action_count = (
        sum(_history_int(value) for value in played_counts.values())
        if isinstance(played_counts, Mapping)
        else 0
    )

    kept_known = known[:MAX_HISTORY_KNOWN_CARDS]
    kept_groups = groups[:MAX_HISTORY_GROUPS]
    filtered_events = [
        event
        for event in events
        if isinstance(event, Mapping)
        and event.get("kind") in _HISTORY_EVENT_KIND
    ]
    kept_events = filtered_events[-MAX_HISTORY_EVENTS:]
    candidates_before = sum(
        len(group.get("candidates") or [])
        for group in groups
        if isinstance(group, Mapping)
    )
    candidate_groups_capped = 0
    candidate_over_per_group_cap = 0
    candidates_kept = 0
    for group in kept_groups:
        if not isinstance(group, Mapping):
            continue
        candidates = group.get("candidates") or []
        if len(candidates) > MAX_HISTORY_GROUP_CANDIDATES:
            candidate_groups_capped += 1
            candidate_over_per_group_cap += (
                len(candidates) - MAX_HISTORY_GROUP_CANDIDATES
            )
        candidates_kept += len(candidates[:MAX_HISTORY_GROUP_CANDIDATES])
    generator_stats = {
        "known_before": len(known),
        "known_kept": len(kept_known),
        "known_dropped": len(known) - len(kept_known),
        "groups_before": len(groups),
        "groups_kept": len(kept_groups),
        "groups_dropped": len(groups) - len(kept_groups),
        "candidates_before": candidates_before,
        "candidates_kept": candidates_kept,
        "candidates_dropped": candidates_before - candidates_kept,
        "candidate_groups_capped": candidate_groups_capped,
        "candidate_over_per_group_cap": candidate_over_per_group_cap,
        "events_before": len(filtered_events),
        "events_kept": len(kept_events),
        "events_dropped": len(filtered_events) - len(kept_events),
    }

    summary_dynamic = _dynamic()
    summary_dynamic[D_HISTORY_KIND] = 0.0
    summary_dynamic[D_HISTORY_HAND_COUNT] = hand_count / 20.0
    summary_dynamic[D_HISTORY_KNOWN_COUNT] = known_count / 20.0
    summary_dynamic[D_HISTORY_UNKNOWN_COUNT] = unknown_count / 20.0
    summary_dynamic[D_HISTORY_MIN] = min_sum / 20.0
    summary_dynamic[D_HISTORY_MAX] = max_sum / 20.0
    summary_dynamic[D_HISTORY_COUNT] = len(groups) / 8.0
    summary_dynamic[D_HISTORY_DECK_RETURNS] = deck_returns / 16.0
    summary_dynamic[D_HISTORY_ACTION_COUNT] = action_count / 32.0
    summary_dynamic[D_HISTORY_TRUSTED] = 1.0 if trusted else 0.0
    _add_state_token(
        tokens,
        token_type=TokenType.HISTORY_SUMMARY,
        role=ROLE_OPP,
        content=_content(dynamic=summary_dynamic),
        priority=1,
    )

    for item in kept_known:
        if not isinstance(item, Mapping):
            continue
        card_id = _history_int(item.get("card_id"))
        dynamic = _dynamic()
        dynamic[D_HISTORY_KIND] = 1.0
        dynamic[D_HISTORY_FLAG] = 1.0
        _add_state_token(
            tokens,
            token_type=TokenType.HISTORY_CARD,
            role=ROLE_OPP,
            content=_content(cache.card(card_id), dynamic=dynamic),
            priority=3,
        )

    for group_index, group in enumerate(kept_groups):
        if not isinstance(group, Mapping):
            continue
        candidates = group.get("candidates") or []
        group_handle = (-1, 0, group_index)
        group_dynamic = _dynamic()
        group_dynamic[D_HISTORY_KIND] = 3.0
        group_dynamic[D_HISTORY_MIN] = _history_int(group.get("min_remaining")) / 20.0
        group_dynamic[D_HISTORY_MAX] = _history_int(group.get("max_remaining")) / 20.0
        group_dynamic[D_HISTORY_COUNT] = len(candidates) / 8.0
        _add_state_token(
            tokens,
            token_type=TokenType.HISTORY_GROUP,
            role=ROLE_OPP,
            content=_content(dynamic=group_dynamic),
            priority=4,
            handle=group_handle,
        )
        for candidate in candidates[:MAX_HISTORY_GROUP_CANDIDATES]:
            if not isinstance(candidate, Mapping):
                continue
            card_id = _history_int(candidate.get("card_id"))
            candidate_dynamic = _dynamic()
            candidate_dynamic[D_HISTORY_KIND] = 2.0
            _add_state_token(
                tokens,
                token_type=TokenType.HISTORY_CARD,
                role=ROLE_OPP,
                content=_content(cache.card(card_id), dynamic=candidate_dynamic),
                priority=4,
                host_handle=group_handle,
                relation="history_member",
            )

    for event in kept_events:
        owner = event.get("owner")
        role = ROLE_MINE if owner == "self" else ROLE_OPP
        card_id = _history_int(event.get("card_id"))
        attack_id = _history_int(event.get("attack_id"))
        event_dynamic = _dynamic()
        event_dynamic[D_HISTORY_KIND] = 4.0
        event_dynamic[D_HISTORY_EVENT_FROM] = (
            _history_int(event.get("from_area")) / 15.0
        )
        event_dynamic[D_HISTORY_EVENT_TO] = (
            _history_int(event.get("to_area")) / 15.0
        )
        event_dynamic[D_HISTORY_EVENT_OWNER] = 0.0 if owner == "self" else 1.0
        event_dynamic[D_HISTORY_EVENT_KIND] = (
            _HISTORY_EVENT_KIND.get(event.get("kind"), 0) / 20.0
        )
        _add_state_token(
            tokens,
            token_type=TokenType.HISTORY_EVENT,
            role=role,
            content=_content(
                card=cache.card(card_id),
                source=cache.attack(attack_id) if attack_id else None,
                effect=cache.effect(card_id) if card_id else None,
                dynamic=event_dynamic,
            ),
            priority=6,
        )
    return generator_stats


def tokenize_decision(
    obs: Mapping[str, Any],
    cache: CardCache,
    seat: int,
    history: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cur = obs.get("current") or {}
    sel = obs.get("select") or {}
    me = int(cur.get("yourIndex") if cur.get("yourIndex") is not None else seat)
    players = cur.get("players") or [{}, {}]
    tokens: list[dict[str, Any]] = []

    # ROOT
    root_dynamic = _dynamic()
    _add_root_features(root_dynamic, cur, sel)
    _add_history_root_features(
        root_dynamic,
        cur=cur,
        history=history,
        cache=cache,
        me=me,
    )
    _add_state_token(
        tokens,
        token_type=TokenType.ROOT,
        role=ROLE_NEUTRAL,
        content=_content(dynamic=root_dynamic),
        priority=0,
    )

    # Context selection root.
    effect_card = sel.get("effect") if isinstance(sel.get("effect"), Mapping) else None
    context_card = sel.get("contextCard") if isinstance(sel.get("contextCard"), Mapping) else None
    effect_id = int(effect_card.get("id") or 0) if effect_card else 0
    context_id = int(context_card.get("id") or 0) if context_card else 0
    context_dynamic = _context_dynamic(cur, sel)
    _add_state_token(
        tokens,
        token_type=TokenType.CONTEXT,
        role=ROLE_CONTEXT,
        content=_content(
            card=cache.card(context_id),
            effect=cache.effect(effect_id or context_id),
            dynamic=context_dynamic,
        ),
        priority=1,
    )

    # Board Pokemon + their attachments.
    board_tokens: list[dict[str, Any]] = []
    for owner in (me, 1 - me):
        player = players[owner] if owner < len(players) else {}
        for zone, active in ((ACTIVE, True), (BENCH, False)):
            if zone == ACTIVE:
                mons = player.get("active") or []
            else:
                mons = player.get("bench") or []
            for slot, pokemon in enumerate(mons):
                if not pokemon:
                    continue
                card_id = int(pokemon.get("id") or 0)
                dynamic = _entity_dynamic(
                    cur=cur,
                    owner=owner,
                    zone=zone,
                    slot=slot,
                    pokemon=pokemon,
                    active=active,
                )
                _add_pokemon_combat_features(
                    dynamic,
                    cur=cur,
                    owner=owner,
                    pokemon=pokemon,
                    cache=cache,
                )
                handle = (owner, zone, slot)
                _add_state_token(
                    tokens,
                    token_type=TokenType.ENTITY,
                    role=ROLE_MINE if owner == me else ROLE_OPP,
                    content=_content(cache.card(card_id), dynamic=dynamic),
                    priority=2,
                    handle=handle,
                )
                for card in (pokemon.get("energyCards") or []) + (pokemon.get("tools") or []):
                    if not isinstance(card, Mapping):
                        continue
                    att_id = int(card.get("id") or 0)
                    att_dynamic = _attachment_dynamic(
                        cur=cur, owner=owner, host_zone=zone, host_slot=slot
                    )
                    _add_state_token(
                        tokens,
                        token_type=TokenType.ATTACHMENT,
                        role=ROLE_MINE if owner == me else ROLE_OPP,
                        content=_content(cache.card(att_id), dynamic=att_dynamic),
                        priority=5,
                        host_handle=handle,
                        relation="attachment",
                    )
                for card in pokemon.get("preEvolution") or []:
                    if not isinstance(card, Mapping):
                        continue
                    att_id = int(card.get("id") or 0)
                    att_dynamic = _attachment_dynamic(
                        cur=cur, owner=owner, host_zone=zone, host_slot=slot
                    )
                    _add_state_token(
                        tokens,
                        token_type=TokenType.ATTACHMENT,
                        role=ROLE_MINE if owner == me else ROLE_OPP,
                        content=_content(cache.card(att_id), dynamic=att_dynamic),
                        priority=5,
                        host_handle=handle,
                        relation="pre_evolution",
                    )

    # My hand (individual for option-target edges).
    my_player = players[me] if me < len(players) else {}
    for index, card in enumerate(my_player.get("hand") or []):
        if not isinstance(card, Mapping):
            continue
        card_id = int(card.get("id") or 0)
        dynamic = _entity_dynamic(
            cur=cur, owner=me, zone=HAND, slot=index, count=1
        )
        _add_state_token(
            tokens,
            token_type=TokenType.ENTITY,
            role=ROLE_MINE,
            content=_content(cache.card(card_id), dynamic=dynamic),
            priority=3,
            handle=(me, HAND, index),
        )

    # Face-down prize locations (identities are hidden, but the slots are public).
    for owner in (me, 1 - me):
        player = players[owner] if owner < len(players) else {}
        prize = player.get("prize") or []
        if not prize:
            continue
        dynamic = _entity_dynamic(
            cur=cur, owner=owner, zone=PRIZE, slot=0, count=len(prize)
        )
        _add_state_token(
            tokens,
            token_type=TokenType.ENTITY,
            role=ROLE_MINE if owner == me else ROLE_OPP,
            content=_content(cache.card(0), dynamic=dynamic),
            priority=4,
            aliases=[(owner, PRIZE, i) for i in range(len(prize))],
        )

    # Stadium.
    for index, card in enumerate(cur.get("stadium") or []):
        if not isinstance(card, Mapping) or card.get("id") is None:
            continue
        owner = int(card.get("playerIndex") or 0)
        dynamic = _entity_dynamic(
            cur=cur, owner=owner, zone=STADIUM, slot=index, count=1
        )
        _add_state_token(
            tokens,
            token_type=TokenType.ENTITY,
            role=ROLE_MINE if owner == me else ROLE_OPP,
            content=_content(cache.card(card.get("id")), dynamic=dynamic),
            priority=4,
            handle=(STADIUM, index),
        )

    # Discards, collapsed by card id.
    for owner in (me, 1 - me):
        player = players[owner] if owner < len(players) else {}
        _add_collapsed_cards(
            tokens,
            cur=cur,
            cards=player.get("discard") or [],
            owner=owner,
            zone=DISCARD,
            cache=cache,
            priority=6,
        )

    # Looking / deck cards exposed by the current selection.  Keep the two
    # zones separate so option_target handles use the right area.
    if cur.get("looking"):
        _add_collapsed_cards(
            tokens,
            cur=cur,
            cards=cur.get("looking") or [],
            owner=me,
            zone=LOOKING,
            cache=cache,
            priority=7,
        )
    if sel.get("deck"):
        _add_collapsed_cards(
            tokens,
            cur=cur,
            cards=sel.get("deck") or [],
            owner=me,
            zone=DECK,
            cache=cache,
            priority=7,
        )

    generator_stats = _add_history_tokens(tokens, history, cache)
    tracker_pool_stats = _add_deck_info_tokens(tokens, history, cache)

    history_tokens_before = Counter(
        t["type"] for t in tokens if t["type"] in _HISTORY_TOKEN_NAMES
    )
    state_tokens_before = len(tokens)

    # Keep the highest-priority state tokens under the token cap.
    tokens.sort(key=lambda t: t["priority"])
    if len(tokens) > MAX_STATE_TOKENS:
        tokens = tokens[:MAX_STATE_TOKENS]

    history_tokens_after = Counter(
        t["type"] for t in tokens if t["type"] in _HISTORY_TOKEN_NAMES
    )
    state_tokens_after = len(tokens)

    handle_to_index: dict[tuple[int, ...], int] = {}
    for index, token in enumerate(tokens):
        if token["handle"] is not None:
            handle_to_index[token["handle"]] = index
        for alias in token.get("aliases") or []:
            handle_to_index[alias] = index

    option_indices: list[int] = []
    options = list(sel.get("option") or [])[:MAX_OPTIONS]
    for order, option in enumerate(options):
        option_type = int(option.get("type") or 0)
        card_id = _resolve_card(cur, sel, seat, option)
        dynamic = _option_dynamic(cur, sel, option, order)
        if option_type == OT_ATTACK:
            card_vec = cache.card(card_id)
            source_vec = cache.attack(option.get("attackId"))
            effect_vec = cache.zero
        elif option_type == OT_SKILL:
            card_vec = cache.card(card_id)
            source_vec = cache.skill(card_id)
            effect_vec = cache.effect(card_id)
        elif option_type == OT_PLAY:
            card_vec = cache.card(card_id)
            source_vec = cache.effect(card_id)
            effect_vec = cache.effect(card_id)
        elif option_type in (OT_ABILITY, OT_EVOLVE, OT_ATTACH, OT_DISCARD):
            card_vec = cache.card(card_id)
            source_vec = cache.skill(card_id)
            effect_vec = cache.effect(card_id)
        else:
            card_vec = cache.card(card_id)
            source_vec = cache.zero
            effect_vec = cache.zero
        option_indices.append(len(tokens))
        tokens.append(
            {
                "type": int(TokenType.OPTION),
                "role": ROLE_OPTION,
                "content": _content(card_vec, source_vec, effect_vec, dynamic),
                "priority": 10,
                "handle": None,
                "host_handle": None,
                "relation": None,
                "target_handle": _target_handle(cur, sel, seat, option),
            }
        )

    stop_index = len(tokens)
    tokens.append(
        {
            "type": int(TokenType.STOP),
            "role": ROLE_OPTION,
            "content": _content(dynamic=_dynamic()),
            "priority": 10,
            "handle": None,
            "host_handle": None,
            "relation": None,
        }
    )

    # Edges: attachment/pre-evolution to host, option to resolved target.
    edges: list[tuple[int, int, int]] = []
    relation_index = {name: i for i, name in enumerate(DEFAULT_RELATION_TYPES)}
    for index, token in enumerate(tokens):
        host_handle = token.get("host_handle")
        if host_handle is not None and host_handle in handle_to_index:
            relation = token.get("relation") or "attachment"
            edges.append(
                (index, handle_to_index[host_handle], relation_index.get(relation, relation_index["other"]))
            )
        target_handle = token.get("target_handle")
        if target_handle is not None and target_handle in handle_to_index:
            edges.append(
                (
                    index,
                    handle_to_index[target_handle],
                    relation_index["option_target"],
                )
            )

    history_member_relation = relation_index.get("history_member")
    history_member_edges = (
        sum(1 for _src, _dst, rel in edges if rel == history_member_relation)
        if history_member_relation is not None
        else 0
    )
    before_by = {
        name: int(history_tokens_before.get(token_type, 0))
        for token_type, name in _HISTORY_TOKEN_NAMES.items()
    }
    after_by = {
        name: int(history_tokens_after.get(token_type, 0))
        for token_type, name in _HISTORY_TOKEN_NAMES.items()
    }
    dropped_by = {
        name: before_by[name] - after_by[name] for name in before_by
    }
    history_stats = {
        "history_present": isinstance(history, Mapping),
        "history_trusted": (
            bool(history.get("history_trusted", True))
            if isinstance(history, Mapping)
            else None
        ),
        "state_tokens_before": state_tokens_before,
        "state_tokens_after": state_tokens_after,
        "state_truncated": state_tokens_before > state_tokens_after,
        "tokens_before": before_by,
        "tokens_after": after_by,
        "tokens_dropped": dropped_by,
        "history_tokens_before": sum(before_by.values()),
        "history_tokens_after": sum(after_by.values()),
        "history_tokens_dropped": sum(dropped_by.values()),
        "history_member_edges": history_member_edges,
        "tracker_pools": tracker_pool_stats,
        "generator_caps": generator_stats,
        "generator_truncated": any(
            generator_stats.get(key, 0)
            for key in (
                "known_dropped",
                "groups_dropped",
                "candidates_dropped",
                "events_dropped",
            )
        ),
    }

    return {
        "content": np.stack([t["content"] for t in tokens], axis=0),
        "token_type": np.asarray([t["type"] for t in tokens], dtype=np.int64),
        "role": np.asarray([t["role"] for t in tokens], dtype=np.int64),
        "mask": np.ones(len(tokens), dtype=bool),
        "option_mask": np.asarray(
            [t["type"] in (int(TokenType.OPTION), int(TokenType.STOP)) for t in tokens],
            dtype=bool,
        ),
        "edges": np.asarray(edges, dtype=np.int64).reshape(-1, 3),
        "option_positions": np.asarray(option_indices, dtype=np.int64),
        "stop_index": int(stop_index),
        "num_options_original": len(sel.get("option") or []),
        "history_stats": history_stats,
    }


def empty_batch() -> dict[str, Any]:
    """Convenience shape for tests."""
    return {
        "content": np.zeros((0, CONTENT_DIM), dtype=np.float32),
        "token_type": np.zeros((0,), dtype=np.int64),
        "role": np.zeros((0,), dtype=np.int64),
        "mask": np.zeros((0,), dtype=bool),
        "option_mask": np.zeros((0,), dtype=bool),
        "edges": np.zeros((0, 3), dtype=np.int64),
    }
