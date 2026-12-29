import unittest

import numpy as np

from bcdataset.history import (
    DECK,
    DISCARD,
    HAND,
    MOVE_CARD,
    MOVE_CARD_REVERSE,
    PLAY,
    PublicHistoryTracker,
)
from bcdataset.tokenizer import (
    CardCache,
    D_HISTORY_HAND_COUNT,
    D_HISTORY_KNOWN_COUNT,
    D_HISTORY_TRUSTED,
    tokenize_decision,
)
from catpv.batch import TokenType


def obs(logs, hand_count=0, *, your_index=0, round_id=1, turn=1):
    return {
        "current": {
            "yourIndex": your_index,
            "round": round_id,
            "turn": turn,
            "players": [
                {"handCount": 0, "active": [], "bench": [], "prize": [], "discard": []},
                {
                    "handCount": hand_count,
                    "active": [],
                    "bench": [],
                    "prize": [],
                    "discard": [],
                },
            ],
        },
        "select": None,
        "logs": logs,
    }


def move_to_hand(serial, card_id):
    return {
        "type": MOVE_CARD,
        "playerIndex": 1,
        "cardId": card_id,
        "serial": serial,
        "fromArea": DECK,
        "toArea": HAND,
    }


def make_cache(n=250):
    return CardCache(
        card_ids=np.arange(1, n + 1, dtype=np.int64),
        card_vecs=np.zeros((n, 64), dtype=np.float32),
        card_effect_vecs=np.zeros((n, 64), dtype=np.float32),
        card_skill_vecs=np.zeros((n, 64), dtype=np.float32),
        attack_ids=np.asarray([], dtype=np.int64),
        attack_vecs=np.zeros((0, 64), dtype=np.float32),
    )


class HistoryTrustTests(unittest.TestCase):
    def test_ambiguous_overlap_marks_untrusted_and_clears_identity(self):
        tracker = PublicHistoryTracker(seat=0)
        a, b, c, d = (
            move_to_hand(1, 5),
            move_to_hand(2, 6),
            move_to_hand(3, 7),
            move_to_hand(4, 8),
        )
        tracker.update(obs([a, b, c], hand_count=3))
        self.assertTrue(tracker.summary()["history_trusted"])
        self.assertEqual(len(tracker.summary()["known_hand"]), 3)

        tracker.update(obs([a, c, d], hand_count=3, turn=2))
        summary = tracker.summary()
        self.assertFalse(summary["history_trusted"])
        self.assertEqual(summary["history_untrusted_reason"], "non_prefix_log_overlap")
        self.assertEqual(summary["ambiguous_overlap_count"], 1)
        self.assertEqual(summary["known_hand"], [])
        self.assertEqual(summary["uncertain_hand"], [])
        self.assertEqual(summary["events"], [])
        self.assertEqual(summary["opp_hand_count"], 3)

    def test_prefix_and_suffix_prefix_overlap_stay_trusted(self):
        tracker = PublicHistoryTracker(seat=0)
        a, b, c, d = (
            move_to_hand(1, 5),
            move_to_hand(2, 6),
            move_to_hand(3, 7),
            move_to_hand(4, 8),
        )
        tracker.update(obs([a, b], hand_count=2))
        tracker.update(obs([a, b, c], hand_count=3, turn=2))
        tracker.update(obs([c, d], hand_count=2, turn=3))
        summary = tracker.summary()
        self.assertTrue(summary["history_trusted"])
        self.assertEqual(summary["ambiguous_overlap_count"], 0)

    def test_extra_shared_log_behind_boundary_overlap_is_ambiguous(self):
        tracker = PublicHistoryTracker(seat=0)
        a, b, c, d = (
            move_to_hand(1, 5),
            move_to_hand(2, 6),
            move_to_hand(3, 7),
            move_to_hand(4, 8),
        )
        tracker.update(obs([a, b, c, d], hand_count=4))
        # c,d are a legitimate suffix->prefix window overlap, but a is also
        # present outside that boundary alignment and must not be consumed as
        # a brand-new event.
        tracker.update(obs([c, d, a], hand_count=4, turn=2))
        summary = tracker.summary()
        self.assertFalse(summary["history_trusted"])
        self.assertEqual(summary["history_untrusted_reason"], "non_prefix_log_overlap")
        self.assertEqual(summary["ambiguous_overlap_count"], 1)
        self.assertEqual(summary["known_hand"], [])

    def test_content_overlap_of_ignored_log_types_stays_trusted(self):
        tracker = PublicHistoryTracker(seat=0)
        turn_start = {"type": 2, "playerIndex": 1}
        draw_reverse = {"type": 5, "playerIndex": 1}
        turn_end = {"type": 3, "playerIndex": 1}
        shuffle = {"type": 0, "playerIndex": 1}
        tracker.update(obs([turn_start, draw_reverse, turn_end], hand_count=0))
        tracker.update(obs([turn_start, turn_end, shuffle], hand_count=0, turn=2))
        summary = tracker.summary()
        self.assertTrue(summary["history_trusted"])
        self.assertEqual(summary["content_overlap_count"], 1)
        self.assertEqual(summary["ambiguous_overlap_count"], 0)

    def test_self_action_and_reverse_deck_to_hand_do_not_taint(self):
        self_play = lambda serial: {
            "type": PLAY,
            "playerIndex": 0,
            "cardId": 5,
            "serial": serial,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        a, b, c, d = (self_play(i) for i in (1, 2, 3, 4))
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(obs([a, b, c], hand_count=0))
        tracker.update(obs([a, c, d], hand_count=0, turn=2))
        summary = tracker.summary()
        self.assertTrue(summary["history_trusted"])
        self.assertEqual(summary["content_overlap_count"], 1)
        self.assertEqual(summary["ambiguous_overlap_count"], 0)

        reverse = lambda serial: {
            "type": MOVE_CARD_REVERSE,
            "playerIndex": 1,
            "serial": serial,
            "fromArea": DECK,
            "toArea": HAND,
        }
        a, b, c, d = (reverse(i) for i in (1, 2, 3, 4))
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(obs([a, b, c], hand_count=0))
        tracker.update(obs([a, c, d], hand_count=0, turn=2))
        summary = tracker.summary()
        self.assertTrue(summary["history_trusted"])
        self.assertEqual(summary["ambiguous_overlap_count"], 0)

    def test_round_reset_restores_trust(self):
        tracker = PublicHistoryTracker(seat=0)
        a, b, c, d = (
            move_to_hand(1, 5),
            move_to_hand(2, 6),
            move_to_hand(3, 7),
            move_to_hand(4, 8),
        )
        tracker.update(obs([a, b, c], hand_count=3))
        tracker.update(obs([a, c, d], hand_count=3, turn=2))
        self.assertFalse(tracker.summary()["history_trusted"])
        tracker.update(obs([], hand_count=0, round_id=2))
        summary = tracker.summary()
        self.assertTrue(summary["history_trusted"])
        self.assertEqual(summary["ambiguous_overlap_count"], 0)
        self.assertIsNone(summary["history_untrusted_reason"])


class HistoryTrustTokenTests(unittest.TestCase):
    def _obs(self):
        return {
            "current": {
                "yourIndex": 0,
                "turn": 1,
                "round": 1,
                "players": [
                    {
                        "active": [],
                        "bench": [],
                        "hand": [],
                        "handCount": 0,
                        "deckCount": 50,
                        "prize": [],
                        "discard": [],
                    },
                    {
                        "active": [],
                        "bench": [],
                        "hand": None,
                        "handCount": 3,
                        "deckCount": 50,
                        "prize": [],
                        "discard": [],
                    },
                ],
                "stadium": [],
                "looking": [],
            },
            "select": {"type": 0, "minCount": 0, "maxCount": 0, "option": []},
        }

    def test_untrusted_history_emits_only_summary(self):
        history = {
            "history_trusted": False,
            "opp_hand_count": 3,
            "known_hand": [{"card_id": 5, "serial": 10}],
            "uncertain_hand": [
                {
                    "group_id": 1,
                    "candidates": [{"card_id": 2, "serial": 20}],
                    "min_remaining": 0,
                    "max_remaining": 1,
                }
            ],
            "events": [{"kind": "attack", "owner": "opp", "card_id": 5}],
            "played_counts": {5: 1},
        }
        out = tokenize_decision(self._obs(), make_cache(), 0, history=history)
        types = out["token_type"].tolist()
        self.assertEqual(types.count(int(TokenType.HISTORY_SUMMARY)), 1)
        self.assertEqual(types.count(int(TokenType.HISTORY_CARD)), 0)
        self.assertEqual(types.count(int(TokenType.HISTORY_GROUP)), 0)
        self.assertEqual(types.count(int(TokenType.HISTORY_EVENT)), 0)
        summary_index = types.index(int(TokenType.HISTORY_SUMMARY))
        dynamic = out["content"][summary_index, 3 * 64 :]
        self.assertAlmostEqual(float(dynamic[D_HISTORY_TRUSTED]), 0.0)
        self.assertAlmostEqual(float(dynamic[D_HISTORY_HAND_COUNT]), 3 / 20.0)
        self.assertAlmostEqual(float(dynamic[D_HISTORY_KNOWN_COUNT]), 0.0)
        self.assertFalse(out["history_stats"]["history_trusted"])
        self.assertEqual(out["history_stats"]["tokens_before"]["summary"], 1)
        self.assertEqual(out["history_stats"]["tokens_before"]["card"], 0)
        self.assertEqual(out["history_stats"]["history_member_edges"], 0)

    def test_trusted_history_stats_and_edges(self):
        history = {
            "history_trusted": True,
            "opp_hand_count": 3,
            "known_hand": [{"card_id": 5, "serial": 10}],
            "uncertain_hand": [
                {
                    "group_id": 1,
                    "candidates": [
                        {"card_id": 2, "serial": 20},
                        {"card_id": 99, "serial": 21},
                    ],
                    "min_remaining": 0,
                    "max_remaining": 1,
                }
            ],
            "events": [{"kind": "attack", "owner": "opp", "card_id": 5}],
            "played_counts": {5: 1},
        }
        out = tokenize_decision(self._obs(), make_cache(), 0, history=history)
        stats = out["history_stats"]
        self.assertTrue(stats["history_trusted"])
        self.assertEqual(stats["tokens_before"]["summary"], 1)
        self.assertEqual(stats["tokens_before"]["card"], 3)
        self.assertEqual(stats["tokens_before"]["group"], 1)
        self.assertEqual(stats["tokens_before"]["event"], 1)
        self.assertEqual(stats["tokens_before"], stats["tokens_after"])
        self.assertEqual(stats["history_member_edges"], 2)

    def test_history_generator_caps_are_reported(self):
        history = {
            "history_trusted": True,
            "opp_hand_count": 20,
            "known_hand": [
                {"card_id": 5, "serial": 100 + i} for i in range(20)
            ],
            "uncertain_hand": [
                {
                    "group_id": g,
                    "candidates": [
                        {"card_id": 2, "serial": 200 + g * 10 + i}
                        for i in range(5)
                    ],
                    "min_remaining": 0,
                    "max_remaining": 5,
                }
                for g in range(10)
            ],
            "events": [
                {"kind": "attack", "owner": "opp", "card_id": 5}
                for _ in range(10)
            ],
            "played_counts": {},
        }
        out = tokenize_decision(self._obs(), make_cache(), 0, history=history)
        caps = out["history_stats"]["generator_caps"]
        self.assertEqual(caps["known_before"], 20)
        self.assertEqual(caps["known_kept"], 16)
        self.assertEqual(caps["known_dropped"], 4)
        self.assertEqual(caps["groups_before"], 10)
        self.assertEqual(caps["groups_kept"], 8)
        self.assertEqual(caps["groups_dropped"], 2)
        self.assertEqual(caps["candidates_before"], 50)
        self.assertEqual(caps["candidates_kept"], 32)
        self.assertEqual(caps["candidate_groups_capped"], 8)
        self.assertEqual(caps["candidate_over_per_group_cap"], 8)
        self.assertEqual(caps["events_before"], 10)
        self.assertEqual(caps["events_kept"], 8)
        self.assertEqual(caps["events_dropped"], 2)
        self.assertTrue(out["history_stats"]["generator_truncated"])

    def test_history_stats_report_truncation(self):
        cache = make_cache()
        state = self._obs()
        state["current"]["players"][0]["discard"] = [
            {"id": i, "serial": i} for i in range(1, 221)
        ]
        history = {
            "history_trusted": True,
            "opp_hand_count": 3,
            "known_hand": [],
            "uncertain_hand": [],
            "events": [
                {"kind": "attack", "owner": "opp", "card_id": 5}
                for _ in range(8)
            ],
            "played_counts": {},
        }
        out = tokenize_decision(state, cache, 0, history=history)
        stats = out["history_stats"]
        self.assertTrue(stats["state_truncated"])
        self.assertGreater(stats["history_tokens_before"], stats["history_tokens_after"])
        self.assertGreater(stats["history_tokens_dropped"], 0)


if __name__ == "__main__":
    unittest.main()
