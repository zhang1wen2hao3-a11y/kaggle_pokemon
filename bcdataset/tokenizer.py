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
DYNAMIC_DIM = 64
CONTENT_DIM = 4 * CACHE_DIM  # card, source, effect, dynamic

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

MAX_STATE_TOKENS = 160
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


@dataclass
class CardCache:
    card_ids: np.ndarray
    card_vecs: np.ndarray
    card_effect_vecs: np.ndarray
    card_skill_vecs: np.ndarray
    attack_ids: np.ndarray
    attack_vecs: np.ndarray

    @classmethod
    def load(cls, path: str) -> "CardCache":
        data = np.load(path)
        return cls(
            card_ids=data["card_ids"],
            card_vecs=data["card_vecs"],
            card_effect_vecs=data["card_effect_vecs"],
            card_skill_vecs=data["card_skill_vecs"],
            attack_ids=data["attack_ids"],
            attack_vecs=data["attack_vecs"],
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
        self.zero = np.zeros(CACHE_DIM, dtype=np.float32)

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


def _add_root_features(dynamic: np.ndarray, cur: Mapping[str, Any], sel: Mapping[str, Any]) -> None:
    players = cur.get("players") or [{}, {}]
    me = int(cur.get("yourIndex") or 0)
    mine = players[me] if len(players) > me else {}
    opp = players[1 - me] if len(players) > 1 - me else {}
    dynamic[D_TURN] = float(cur.get("turn") or 0) / 30.0
    dynamic[D_TURN_ACTION] = float(cur.get("turnActionCount") or 0) / 20.0
    dynamic[D_ROUND] = float(cur.get("round") or 0) / 20.0
    dynamic[D_YOUR_INDEX] = float(me)
    dynamic[D_FIRST_PLAYER] = float(bool(cur.get("firstPlayer")))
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


def tokenize_decision(
    obs: Mapping[str, Any], cache: CardCache, seat: int
) -> dict[str, Any]:
    cur = obs.get("current") or {}
    sel = obs.get("select") or {}
    me = int(cur.get("yourIndex") if cur.get("yourIndex") is not None else seat)
    players = cur.get("players") or [{}, {}]
    tokens: list[dict[str, Any]] = []

    # ROOT
    root_dynamic = _dynamic()
    _add_root_features(root_dynamic, cur, sel)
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

    # Keep the highest-priority state tokens under the 160-token cap.
    tokens.sort(key=lambda t: t["priority"])
    if len(tokens) > MAX_STATE_TOKENS:
        tokens = tokens[:MAX_STATE_TOKENS]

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
