import unittest

import numpy as np

from bcdataset.replay import iter_zero_pick_decisions
from bcdataset.rounds import round_winners
from bcdataset.tokenizer import CONTENT_DIM, CardCache, tokenize_decision


def zero_cache():
    return CardCache(
        card_ids=np.asarray([], dtype=np.int64),
        card_vecs=np.zeros((0, 64), dtype=np.float32),
        card_effect_vecs=np.zeros((0, 64), dtype=np.float32),
        card_skill_vecs=np.zeros((0, 64), dtype=np.float32),
        attack_ids=np.asarray([], dtype=np.int64),
        attack_vecs=np.zeros((0, 64), dtype=np.float32),
    )


class TokenizerTests(unittest.TestCase):
    def test_tokens_include_root_options_and_stop(self):
        obs = {
            "current": {
                "yourIndex": 0,
                "turn": 2,
                "round": 1,
                "players": [
                    {
                        "active": [{"id": 1, "hp": 10, "maxHp": 10}],
                        "bench": [],
                        "hand": [{"id": 2}],
                        "handCount": 1,
                        "deckCount": 50,
                        "prize": [None] * 6,
                        "discard": [],
                    },
                    {
                        "active": [{"id": 3, "hp": 10, "maxHp": 10}],
                        "bench": [],
                        "hand": None,
                        "handCount": 2,
                        "deckCount": 50,
                        "prize": [None] * 6,
                        "discard": [],
                    },
                ],
                "stadium": [],
                "looking": None,
            },
            "select": {
                "type": 0,
                "context": 0,
                "minCount": 1,
                "maxCount": 1,
                "option": [
                    {"type": 7, "index": 0},
                    {"type": 7, "index": 0},
                ],
            },
        }
        out = tokenize_decision(obs, zero_cache(), 0)
        self.assertEqual(
            out["content"].shape,
            (out["token_type"].shape[0], CONTENT_DIM),
        )
        self.assertEqual(out["option_positions"].shape, (2,))
        self.assertEqual(int(out["option_mask"].sum()), 3)
        self.assertEqual(int(out["token_type"][out["stop_index"]]), 5)
        self.assertEqual(out["content"].dtype, np.float32)


class RoundTests(unittest.TestCase):
    def test_round_winners_from_win_flags(self):
        def step(round_id, turn, wins):
            cur = {
                "round": round_id,
                "turn": turn,
                "players": [
                    {"win": wins[0]},
                    {"win": wins[1]},
                ],
            }
            return [{"observation": {"current": cur}}, {"observation": {"current": cur}}]

        steps = [
            step(1, 1, (0, 0)),
            step(1, 2, (0, 0)),
            step(2, 0, (1, 0)),
            step(2, 1, (1, 0)),
            step(3, 0, (1, 1)),
            step(3, 1, (1, 1)),
            step(3, 2, (1, 1)),
        ]
        self.assertEqual(round_winners(steps, [1, -1]), {1: 0, 2: 1, 3: 0})


class ZeroPickTests(unittest.TestCase):
    def test_zero_pick_select_is_detected(self):
        optional = {
            "type": 1,
            "minCount": 0,
            "maxCount": 2,
            "option": [
                {"type": 3, "area": 2, "index": 0, "playerIndex": 0},
                {"type": 3, "area": 2, "index": 1, "playerIndex": 0},
            ],
        }
        main = {
            "type": 0,
            "minCount": 1,
            "maxCount": 1,
            "option": [{"type": 7, "index": 0}],
        }

        def ent(select, action=None):
            return {
                "action": action or [],
                "observation": {"current": {"round": 1}, "select": select},
            }

        steps = [
            [ent(optional), ent(None)],
            [ent(optional), ent(None)],
            [ent(main), ent(None)],
        ]
        found = list(iter_zero_pick_decisions(steps))
        self.assertEqual(len(found), 1)
        step, seat, obs, action = found[0]
        self.assertEqual((step, seat, action), (0, 0, []))
        self.assertEqual(obs["select"], optional)

    def test_nonempty_action_resolves_select(self):
        optional = {
            "type": 1,
            "minCount": 0,
            "maxCount": 2,
            "option": [{"type": 3, "area": 2, "index": 0, "playerIndex": 0}],
        }
        main = {
            "type": 0,
            "minCount": 1,
            "maxCount": 1,
            "option": [{"type": 7, "index": 0}],
        }

        def ent(select, action=None):
            return {
                "action": action or [],
                "observation": {"current": {"round": 1}, "select": select},
            }

        steps = [
            [ent(optional), ent(None)],
            [ent(optional, [0]), ent(None)],
            [ent(main), ent(None)],
        ]
        self.assertEqual(list(iter_zero_pick_decisions(steps)), [])


if __name__ == "__main__":
    unittest.main()
