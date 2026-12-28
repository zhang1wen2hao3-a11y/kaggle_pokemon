import unittest

import numpy as np

from bcdataset.tokenizer import CardCache, tokenize_decision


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


def obs(select, players=None, stadium=None):
    return {
        "current": {
            "yourIndex": 0,
            "turn": 1,
            "round": 1,
            "players": players
            or [
                player(),
                player(hand=None, handCount=0),
            ],
            "stadium": stadium or [],
            "looking": [],
        },
        "select": select,
    }


def option_targets(out):
    option_pos = int(out["option_positions"][0])
    edges = out["edges"]
    return [
        int(dst)
        for src, dst, etype in edges.tolist()
        if int(src) == option_pos and int(etype) == 4
    ]


class TokenizerFixTests(unittest.TestCase):
    def test_energy_option_resolves_attached_card_and_host_target(self):
        active = {"id": 1, "hp": 10, "maxHp": 10, "energyCards": [{"id": 99, "serial": 7}]}
        out = tokenize_decision(
            obs(
                {
                    "type": 4,
                    "minCount": 1,
                    "maxCount": 1,
                    "option": [
                        {"type": 6, "area": 4, "index": 0, "energyIndex": 0, "count": 1}
                    ],
                },
                players=[player(active=[active]), player(active=[{"id": 1}], hand=None)],
            ),
            make_cache(),
            0,
        )
        pos = int(out["option_positions"][0])
        self.assertTrue(np.all(out["content"][pos, :64] == 99.0))
        targets = option_targets(out)
        self.assertEqual(len(targets), 1)
        self.assertTrue(np.all(out["content"][targets[0], :64] == 1.0))

    def test_stadium_ability_option_links_to_stadium(self):
        out = tokenize_decision(
            obs(
                {
                    "type": 0,
                    "minCount": 1,
                    "maxCount": 1,
                    "option": [{"type": 10, "area": 7, "index": 0}],
                },
                players=[
                    player(active=[{"id": 1}]),
                    player(active=[{"id": 1}], hand=None),
                ],
                stadium=[{"id": 5, "playerIndex": 1}],
            ),
            make_cache(),
            0,
        )
        targets = option_targets(out)
        self.assertEqual(len(targets), 1)
        self.assertTrue(np.all(out["content"][targets[0], :64] == 5.0))

    def test_card_option_targets_discard_deck_and_prize_slots(self):
        cache = make_cache()
        cases = [
            (
                "discard",
                [
                    player(active=[{"id": 1}], discard=[{"id": 2}]),
                    player(active=[{"id": 1}], hand=None),
                ],
                {"type": 1, "minCount": 1, "maxCount": 1, "option": [{"type": 3, "area": 3, "index": 0, "playerIndex": 0}]},
                2.0,
            ),
            (
                "deck",
                [
                    player(active=[{"id": 1}]),
                    player(active=[{"id": 1}], hand=None),
                ],
                {
                    "type": 1,
                    "minCount": 1,
                    "maxCount": 1,
                    "deck": [{"id": 2}],
                    "option": [{"type": 3, "area": 1, "index": 0, "playerIndex": 0}],
                },
                2.0,
            ),
            (
                "prize",
                [
                    player(active=[{"id": 1}], prize=[None] * 6),
                    player(active=[{"id": 1}], hand=None),
                ],
                {"type": 1, "minCount": 1, "maxCount": 1, "option": [{"type": 3, "area": 6, "index": 2, "playerIndex": 0}]},
                0.0,
            ),
        ]
        for name, players, select, expected in cases:
            with self.subTest(name=name):
                out = tokenize_decision(obs(select, players=players), cache, 0)
                targets = option_targets(out)
                self.assertEqual(len(targets), 1)
                self.assertTrue(np.all(out["content"][targets[0], :64] == expected))


if __name__ == "__main__":
    unittest.main()
