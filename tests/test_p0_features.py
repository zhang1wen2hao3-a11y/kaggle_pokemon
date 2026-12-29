import unittest

import numpy as np

from bcdataset.deck_info import DeckInfoTracker
from bcdataset.history import (
    ATTACK,
    DECK,
    HAND,
    PLAY,
    PublicHistoryTracker,
)
from bcdataset.tokenizer import (
    CardCache,
    D_ACTOR_SEAT,
    D_ATTACK_BASE,
    D_ENERGY_TYPE_BASE,
    D_FIRST_DECIDED,
    D_FIRST_PLAYER,
    D_HIST_LAST_ACTOR,
    D_HIST_MY_ATTACK,
    D_HIST_MY_LAST_TYPE,
    D_HIST_OPP_ATTACK,
    D_HIST_TURN_GAP,
    D_HP_FRAC,
    D_LAST_ATTACK_MY,
    D_LAST_ATTACK_OPP,
    D_MY_PRIZE_KNOWN_COUNT,
    D_MY_PRIZES_KNOWN,
    D_MY_UNSEEN_COUNT,
    D_OPP_REVEALED_COUNT,
    D_PARITY,
    D_RES_HIT,
    D_RETREAT_OK,
    D_SUPPORTER_MY,
    D_SUPPORTER_OPP,
    D_TOP_AFFORDABLE,
    D_TOP_IS_ATTACK,
    D_TOP_KNOWN,
    D_WEAK_HIT,
    tokenize_decision,
)
from catpv.batch import TokenType


def player(active=None, hand=None, deck_count=50, prize=None):
    return {
        "active": active or [],
        "bench": [],
        "hand": [] if hand is None else hand,
        "handCount": len(hand or []),
        "deckCount": deck_count,
        "prize": prize or [],
        "discard": [],
        "benchMax": 5,
    }


def make_obs(
    *,
    players=None,
    logs=None,
    first_player=1,
    turn=5,
    your_index=0,
    select=None,
):
    return {
        "current": {
            "yourIndex": your_index,
            "firstPlayer": first_player,
            "turn": turn,
            "round": 1,
            "players": players or [player(), player(hand=None)],
            "stadium": [],
            "looking": [],
        },
        "select": select
        or {"type": 0, "minCount": 0, "maxCount": 0, "option": []},
        "logs": logs or [],
    }


def scalar_cache():
    return CardCache(
        card_ids=np.asarray([5, 6], dtype=np.int64),
        card_vecs=np.asarray([[5.0] * 64, [6.0] * 64], dtype=np.float32),
        card_effect_vecs=np.zeros((2, 64), dtype=np.float32),
        card_skill_vecs=np.zeros((2, 64), dtype=np.float32),
        attack_ids=np.asarray([100], dtype=np.int64),
        attack_vecs=np.zeros((1, 64), dtype=np.float32),
        card_energy_types=np.asarray([1, 2], dtype=np.int64),
        card_weakness=np.asarray([-1, 1], dtype=np.int64),
        card_resistance=np.asarray([-1, -1], dtype=np.int64),
        card_retreat=np.asarray([1, 0], dtype=np.int64),
        card_is_supporter=np.asarray([False, False], dtype=np.bool_),
        card_top_attack_ids=np.asarray([[100, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
        attack_costs=np.asarray([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32),
        attack_damage=np.asarray([50.0], dtype=np.float32),
    )


class P0FeatureTests(unittest.TestCase):
    def test_first_player_and_parity_are_correct(self):
        out = tokenize_decision(make_obs(first_player=1, turn=5), scalar_cache(), 0)
        root = int(out["token_type"].tolist().index(int(TokenType.ROOT)))
        dyn = out["content"][root, 3 * 64 :]
        self.assertAlmostEqual(float(dyn[D_FIRST_PLAYER]), 0.0)
        self.assertAlmostEqual(float(dyn[D_FIRST_DECIDED]), 1.0)
        self.assertAlmostEqual(float(dyn[D_ACTOR_SEAT]), 1.0)
        self.assertAlmostEqual(float(dyn[D_PARITY]), 1.0)

        undecided = tokenize_decision(make_obs(first_player=-1, turn=2), scalar_cache(), 0)
        root = int(undecided["token_type"].tolist().index(int(TokenType.ROOT)))
        dyn = undecided["content"][root, 3 * 64 :]
        self.assertAlmostEqual(float(dyn[D_FIRST_PLAYER]), 0.0)
        self.assertAlmostEqual(float(dyn[D_FIRST_DECIDED]), 0.0)
        self.assertAlmostEqual(float(dyn[D_ACTOR_SEAT]), 0.0)

    def test_pokemon_combat_features(self):
        me_active = {
            "id": 5,
            "serial": 11,
            "hp": 70,
            "maxHp": 100,
            "energies": [1],
            "energyCards": [],
            "tools": [],
            "preEvolution": [],
            "appearThisTurn": False,
        }
        opp_active = {
            "id": 6,
            "serial": 22,
            "hp": 100,
            "maxHp": 100,
            "energies": [],
            "energyCards": [],
            "tools": [],
            "preEvolution": [],
            "appearThisTurn": False,
        }
        observation = make_obs(
            players=[
                player(active=[me_active], hand=[]),
                player(active=[opp_active], hand=None),
            ]
        )
        out = tokenize_decision(observation, scalar_cache(), 0)
        for index, token_type in enumerate(out["token_type"]):
            if token_type != int(TokenType.ENTITY):
                continue
            if float(out["content"][index, 0]) != 5.0:
                continue
            dyn = out["content"][index, 3 * 64 :]
            self.assertAlmostEqual(float(dyn[D_HP_FRAC]), 0.7)
            self.assertAlmostEqual(float(dyn[D_ENERGY_TYPE_BASE + 1]), 1 / 3.0)
            self.assertAlmostEqual(float(dyn[D_ATTACK_BASE]), 1.0)
            self.assertAlmostEqual(float(dyn[D_ATTACK_BASE + 1]), 50 / 300.0)
            self.assertAlmostEqual(float(dyn[D_ATTACK_BASE + 2]), 0.0)
            self.assertAlmostEqual(float(dyn[D_WEAK_HIT]), 1.0)
            self.assertAlmostEqual(float(dyn[D_RES_HIT]), 0.0)
            self.assertAlmostEqual(float(dyn[D_RETREAT_OK]), 1.0)
            return
        self.fail("active Pokemon token not found")

    def test_history_root_features(self):
        me_active = {"id": 5, "serial": 11, "hp": 100, "maxHp": 100, "energies": [1]}
        opp_active = {"id": 6, "serial": 22, "hp": 100, "maxHp": 100, "energies": []}
        history = {
            "action_history": [
                {"turn": 1, "actor": "self", "type": PLAY, "card_id": 5},
                {"turn": 2, "actor": "opp", "type": ATTACK, "attack_id": 100},
                {"turn": 2, "actor": "self", "type": ATTACK, "attack_id": 100},
            ],
            "last_attacks": [
                {"attack_id": 100, "serial": 11},
                {"attack_id": 100, "serial": 22},
            ],
            "supporter_now": [5, 0],
            "supporter_prev": [0, 6],
            "top_ids": [5],
            "top_turn": 5,
            "my_prize_known": {"5": 1},
            "my_unseen": {"5": 2},
            "opp_revealed": {"6": 1},
        }
        observation = make_obs(
            players=[
                player(active=[me_active], hand=[]),
                player(active=[opp_active], hand=None),
            ],
            turn=5,
        )
        out = tokenize_decision(observation, scalar_cache(), 0, history=history)
        root = int(out["token_type"].tolist().index(int(TokenType.ROOT)))
        dyn = out["content"][root, 3 * 64 :]
        self.assertAlmostEqual(float(dyn[D_LAST_ATTACK_MY]), 100 / 2000.0)
        self.assertAlmostEqual(float(dyn[D_LAST_ATTACK_OPP]), 100 / 2000.0)
        self.assertAlmostEqual(float(dyn[D_SUPPORTER_MY]), 5 / 1431.0)
        self.assertAlmostEqual(float(dyn[D_SUPPORTER_OPP]), 6 / 1431.0)
        self.assertAlmostEqual(float(dyn[D_HIST_MY_ATTACK]), 1 / 3.0)
        self.assertAlmostEqual(float(dyn[D_HIST_OPP_ATTACK]), 1 / 3.0)
        self.assertAlmostEqual(float(dyn[D_HIST_MY_LAST_TYPE]), ATTACK / 16.0)
        self.assertAlmostEqual(float(dyn[D_HIST_LAST_ACTOR]), 1.0)
        self.assertAlmostEqual(float(dyn[D_HIST_TURN_GAP]), 0.3)
        self.assertAlmostEqual(float(dyn[D_TOP_KNOWN]), 1.0)
        self.assertAlmostEqual(float(dyn[D_TOP_IS_ATTACK]), 1.0)
        self.assertAlmostEqual(float(dyn[D_TOP_AFFORDABLE]), 1.0)
        self.assertAlmostEqual(float(dyn[D_MY_PRIZES_KNOWN]), 1.0)
        self.assertAlmostEqual(float(dyn[D_MY_PRIZE_KNOWN_COUNT]), 1 / 6.0)
        self.assertAlmostEqual(float(dyn[D_MY_UNSEEN_COUNT]), 2 / 60.0)
        self.assertAlmostEqual(float(dyn[D_OPP_REVEALED_COUNT]), 1 / 60.0)
        types = out["token_type"].tolist()
        self.assertEqual(types.count(int(TokenType.MY_UNSEEN)), 1)
        self.assertEqual(types.count(int(TokenType.MY_PRIZE_KNOWN)), 1)
        self.assertEqual(types.count(int(TokenType.OPP_REVEALED)), 1)

    def test_tracker_records_both_player_action_history(self):
        tracker = PublicHistoryTracker(
            seat=0,
            record_actions=True,
            supporter_ids={7},
        )
        logs = [
            {"type": PLAY, "playerIndex": 0, "cardId": 7, "serial": 90},
            {"type": ATTACK, "playerIndex": 1, "cardId": 6, "serial": 22, "attackId": 100},
            {"type": 3, "playerIndex": 0},
        ]
        tracker.update(make_obs(logs=logs))
        summary = tracker.summary()
        self.assertEqual([e["actor"] for e in summary["action_history"]], ["self", "opp"])
        self.assertEqual([e["type"] for e in summary["action_history"]], [PLAY, ATTACK])
        self.assertEqual(summary["last_attacks"][1], {"attack_id": 100, "serial": 22})
        self.assertEqual(summary["supporter_prev"][0], 7)
        self.assertEqual(summary["supporter_now"][0], 0)

    def test_deck_info_tracker_unseen_prize_and_top(self):
        deck = [5] * 60
        tracker = DeckInfoTracker(deck)
        deck_cards = [{"id": 5, "serial": i, "playerIndex": 0} for i in range(54)]
        observation = make_obs(
            players=[player(deck_count=54, prize=[None] * 6), player(hand=None)],
            select={"type": 1, "deck": deck_cards, "option": []},
        )
        tracker.update(observation)
        summary = tracker.summary()
        self.assertEqual(summary["my_prize_known"], {5: 6})
        self.assertEqual(summary["my_unseen"], {5: 54})

        own_move = {
            "type": 6,
            "playerIndex": 0,
            "cardId": 5,
            "serial": 88,
            "fromArea": HAND,
            "toArea": DECK,
        }
        opp_move = {
            "type": 6,
            "playerIndex": 1,
            "cardId": 6,
            "serial": 89,
            "fromArea": HAND,
            "toArea": DECK,
        }
        tracker.update(make_obs(logs=[own_move, opp_move]))
        summary = tracker.summary()
        self.assertEqual(summary["top_ids"], [5])
        self.assertEqual(summary["opp_revealed"], {6: 1})


if __name__ == "__main__":
    unittest.main()
