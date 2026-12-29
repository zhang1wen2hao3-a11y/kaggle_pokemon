import unittest

import numpy as np

from bcdataset.tokenizer import (
    CardCache,
    D_ENERGY_ATTACHED,
    D_HISTORY_HAND_COUNT,
    D_RETREATED,
    D_STADIUM_PLAYED,
    D_SUPPORTER_PLAYED,
    tokenize_decision,
)
from catpv.batch import TokenType
from catpv.config import DEFAULT_RELATION_TYPES


def make_cache():
    return CardCache(
        card_ids=np.asarray([1, 2, 5, 99], dtype=np.int64),
        card_vecs=np.asarray(
            [
                [1.0] * 64,
                [2.0] * 64,
                [5.0] * 64,
                [99.0] * 64,
            ],
            dtype=np.float32,
        ),
        card_effect_vecs=np.zeros((4, 64), dtype=np.float32),
        card_skill_vecs=np.zeros((4, 64), dtype=np.float32),
        attack_ids=np.asarray([], dtype=np.int64),
        attack_vecs=np.zeros((0, 64), dtype=np.float32),
    )


def player(active=None, **kwargs):
    data = {
        "active": active if active is not None else [],
        "bench": [],
        "hand": [],
        "handCount": 0,
        "deckCount": 50,
        "prize": [],
        "discard": [],
    }
    data.update(kwargs)
    return data


def obs(select, players=None):
    return {
        "current": {
            "yourIndex": 0,
            "turn": 1,
            "round": 1,
            "players": players
            or [
                player(),
                player(hand=None, handCount=3),
            ],
            "stadium": [],
            "looking": [],
        },
        "select": select,
    }


class HistoryTokenTests(unittest.TestCase):
    def test_current_turn_action_flags_are_encoded_in_root(self):
        observation = obs(
            {
                "type": 0,
                "minCount": 0,
                "maxCount": 0,
                "option": [],
            }
        )
        observation["current"].update(
            {
                "supporterPlayed": True,
                "stadiumPlayed": True,
                "energyAttached": True,
                "retreated": True,
            }
        )
        out = tokenize_decision(observation, make_cache(), 0)
        root_index = int(out["token_type"].tolist().index(int(TokenType.ROOT)))
        dynamic = out["content"][root_index, 3 * 64 :]
        self.assertAlmostEqual(float(dynamic[D_SUPPORTER_PLAYED]), 1.0)
        self.assertAlmostEqual(float(dynamic[D_STADIUM_PLAYED]), 1.0)
        self.assertAlmostEqual(float(dynamic[D_ENERGY_ATTACHED]), 1.0)
        self.assertAlmostEqual(float(dynamic[D_RETREATED]), 1.0)

    def test_internal_group_events_are_not_tokenized(self):
        history = {
            "opp_hand_count": 1,
            "known_hand": [],
            "uncertain_hand": [],
            "events": [
                {"kind": "hand_uncertain_created", "owner": "opp", "card_id": 5},
                {"kind": "hand_uncertain_resolved", "owner": "opp", "card_id": 5},
                {"kind": "hand_uncertain_dropped", "owner": "opp", "card_id": 5},
                {"kind": "hand_count_conflict", "owner": "opp", "card_id": 5},
                {"kind": "attack", "owner": "opp", "card_id": 5, "attack_id": 1},
            ],
            "played_counts": {},
        }
        out = tokenize_decision(
            obs(
                {
                    "type": 0,
                    "minCount": 0,
                    "maxCount": 0,
                    "option": [],
                }
            ),
            make_cache(),
            0,
            history=history,
        )
        self.assertEqual(
            out["token_type"].tolist().count(int(TokenType.HISTORY_EVENT)), 1
        )
        self.assertEqual(
            out["history_stats"]["generator_caps"]["events_before"], 1
        )

    def test_history_summary_cards_groups_and_events_are_tokenized(self):
        history = {
            "opp_hand_count": 3,
            "known_hand": [
                {"serial": 10, "card_id": 5},
            ],
            "uncertain_hand": [
                {
                    "group_id": 1,
                    "candidates": [
                        {"serial": 20, "card_id": 2},
                        {"serial": 21, "card_id": 99},
                    ],
                    "min_remaining": 0,
                    "max_remaining": 1,
                }
            ],
            "events": [
                {
                    "kind": "returned_to_deck",
                    "owner": "opp",
                    "card_id": 5,
                    "serial": 10,
                    "from_area": 2,
                    "to_area": 1,
                },
                {
                    "kind": "attack",
                    "owner": "opp",
                    "card_id": 5,
                    "attack_id": 999,
                },
            ],
            "played_counts": {5: 1},
        }
        out = tokenize_decision(
            obs(
                {
                    "type": 0,
                    "minCount": 0,
                    "maxCount": 0,
                    "option": [],
                }
            ),
            make_cache(),
            0,
            history=history,
        )
        types = out["token_type"].tolist()
        self.assertEqual(types.count(int(TokenType.HISTORY_SUMMARY)), 1)
        self.assertEqual(types.count(int(TokenType.HISTORY_GROUP)), 1)
        self.assertEqual(types.count(int(TokenType.HISTORY_CARD)), 3)
        self.assertGreaterEqual(types.count(int(TokenType.HISTORY_EVENT)), 2)
        self.assertEqual(types.count(int(TokenType.STOP)), 1)
        self.assertEqual(int(out["stop_index"]), len(types) - 1)

        history_indices = [
            i
            for i, token_type in enumerate(types)
            if token_type
            in {
                int(TokenType.HISTORY_SUMMARY),
                int(TokenType.HISTORY_CARD),
                int(TokenType.HISTORY_GROUP),
                int(TokenType.HISTORY_EVENT),
            }
        ]
        self.assertTrue(history_indices)
        self.assertFalse(out["option_mask"][history_indices].any())

        summary_index = types.index(int(TokenType.HISTORY_SUMMARY))
        dynamic = out["content"][summary_index, 3 * 64 :]
        self.assertAlmostEqual(float(dynamic[D_HISTORY_HAND_COUNT]), 3 / 20.0)

        relation_index = DEFAULT_RELATION_TYPES.index("history_member")
        group_indices = [
            i for i, token_type in enumerate(types) if token_type == int(TokenType.HISTORY_GROUP)
        ]
        edge_rows = out["edges"].tolist()
        self.assertTrue(
            any(
                dst in group_indices and etype == relation_index
                for _src, dst, etype in edge_rows
            )
        )


if __name__ == "__main__":
    unittest.main()
