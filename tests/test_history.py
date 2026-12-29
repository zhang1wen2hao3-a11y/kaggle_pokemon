import unittest

from bcdataset.history import (
    ATTACK,
    DECK,
    DEVOLVE,
    DISCARD,
    HAND,
    MOVE_CARD,
    MOVE_CARD_REVERSE,
    PLAY,
    PublicHistoryTracker,
)


def make_obs(logs, hand_count=0, *, your_index=0, round_id=1, turn=1):
    return {
        "current": {
            "yourIndex": your_index,
            "round": round_id,
            "turn": turn,
            "players": [
                {"handCount": 0},
                {"handCount": hand_count},
            ],
        },
        "select": None,
        "logs": logs,
    }


def move_to_hand(serial, card_id=5, player=1):
    return {
        "type": MOVE_CARD,
        "playerIndex": player,
        "cardId": card_id,
        "serial": serial,
        "fromArea": DECK,
        "toArea": HAND,
    }


class HistoryTrackerTests(unittest.TestCase):
    def test_public_reveal_tracks_known_hand_and_play_removes_it(self):
        tracker = PublicHistoryTracker(seat=0)
        self.assertTrue(tracker.update(make_obs([move_to_hand(10)], hand_count=1)))
        summary = tracker.summary()
        self.assertEqual(summary["known_hand"], [{"card_id": 5, "serial": 10}])
        self.assertEqual(summary["opp_hand_count"], 1)
        self.assertEqual(summary["public_to_hand"][0]["in_hand"], True)
        self.assertEqual(len(tracker.events), 1)

        log = {
            "type": PLAY,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        self.assertTrue(tracker.update(make_obs([log], hand_count=0)))
        summary = tracker.summary()
        self.assertEqual(summary["known_hand"], [])
        self.assertTrue(any(e["kind"] == "hand_left" for e in summary["events"]))

    def test_devolve_returns_card_to_known_hand(self):
        tracker = PublicHistoryTracker(seat=0, record_actions=True)
        devolve = {
            "type": DEVOLVE,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "cardIdTarget": 6,
            "serialTarget": 11,
        }
        tracker.update(make_obs([devolve], hand_count=1))
        summary = tracker.summary()
        self.assertEqual(
            summary["known_hand"],
            [{"card_id": 5, "serial": 10}],
        )

    def test_stale_devolve_for_public_card_is_not_readded(self):
        tracker = PublicHistoryTracker(seat=0, record_actions=True)
        devolve = {
            "type": DEVOLVE,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "cardIdTarget": 6,
            "serialTarget": 11,
        }
        observation = make_obs([devolve], hand_count=0)
        observation["current"]["players"][1]["bench"] = [{"id": 5, "serial": 10}]
        tracker.update(observation)
        self.assertEqual(tracker.summary()["known_hand"], [])

    def test_devoved_card_moved_from_board_is_removed(self):
        tracker = PublicHistoryTracker(seat=0, record_actions=True)
        devolve = {
            "type": DEVOLVE,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "cardIdTarget": 6,
            "serialTarget": 11,
        }
        move = {
            "type": MOVE_CARD,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "fromArea": 4,
            "toArea": 1,
        }
        tracker.update(make_obs([devolve, move], hand_count=0))
        self.assertEqual(tracker.summary()["known_hand"], [])

    def test_blind_exit_creates_uncertain_group(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(
            make_obs([move_to_hand(1), move_to_hand(2)], hand_count=2)
        )
        self.assertEqual(len(tracker.known_hand), 2)

        reverse = {
            "type": MOVE_CARD_REVERSE,
            "playerIndex": 1,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        tracker.update(make_obs([reverse], hand_count=1))
        summary = tracker.summary()
        self.assertEqual(summary["known_hand"], [])
        self.assertEqual(len(summary["uncertain_hand"]), 1)
        group = summary["uncertain_hand"][0]
        self.assertEqual(len(group["candidates"]), 2)
        self.assertEqual((group["min_remaining"], group["max_remaining"]), (1, 1))
        self.assertTrue(any(e["kind"] == "hand_invalidated" for e in summary["events"]))

    def test_group_max_can_grow_when_hand_has_room(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(
            make_obs([move_to_hand(1), move_to_hand(2), move_to_hand(3)], hand_count=3)
        )
        reverse = {
            "type": MOVE_CARD_REVERSE,
            "playerIndex": 1,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        tracker.update(make_obs([reverse], hand_count=2))
        group = tracker.summary()["uncertain_hand"][0]
        self.assertEqual((group["min_remaining"], group["max_remaining"]), (2, 2))
        tracker.update(make_obs([], hand_count=3))
        group = tracker.summary()["uncertain_hand"][0]
        self.assertEqual((group["min_remaining"], group["max_remaining"]), (2, 3))

    def test_hand_count_conflict_downgrades_known_cards(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(
            make_obs([move_to_hand(1), move_to_hand(2)], hand_count=2)
        )
        tracker.update(make_obs([], hand_count=0))
        summary = tracker.summary()
        self.assertEqual(summary["known_hand"], [])
        self.assertEqual(summary["uncertain_hand"], [])
        self.assertTrue(any(e["kind"] == "hand_count_conflict" for e in summary["events"]))

    def test_suffix_log_dedup(self):
        tracker = PublicHistoryTracker(seat=0)
        first = move_to_hand(1)
        second = move_to_hand(2, card_id=6)
        tracker.update(make_obs([first], hand_count=1))
        events = len(tracker.events)
        tracker.update(make_obs([first, second], hand_count=2))
        self.assertEqual(len(tracker.summary()["known_hand"]), 2)
        self.assertEqual(len(tracker.events), events + 1)

        # Exact duplicate of the last observation is a no-op.
        self.assertFalse(tracker.update(make_obs([first, second], hand_count=2)))
        self.assertEqual(len(tracker.summary()["known_hand"]), 2)
        self.assertEqual(len(tracker.events), events + 1)

        # An identical log batch with a changed current state must not re-consume
        # the logs; only the handCount invariant is rechecked.
        self.assertTrue(
            tracker.update(make_obs([first, second], hand_count=2, turn=2))
        )
        self.assertEqual(len(tracker.summary()["known_hand"]), 2)
        self.assertEqual(len(tracker.events), events + 1)

    def test_overlapping_log_window_does_not_reprocess_old_events(self):
        tracker = PublicHistoryTracker(seat=0)
        old_ignored = {"type": 0, "playerIndex": 0}
        move_a = {
            "type": MOVE_CARD,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "fromArea": HAND,
            "toArea": DECK,
        }
        move_b = {
            "type": MOVE_CARD,
            "playerIndex": 1,
            "cardId": 6,
            "serial": 11,
            "fromArea": HAND,
            "toArea": DECK,
        }
        tracker.update(make_obs([old_ignored, move_a], hand_count=1))
        tracker.update(make_obs([move_a, move_b], hand_count=1))
        returns = [
            e for e in tracker.events
            if e.kind == "returned_to_deck" and e.owner == "opp"
        ]
        self.assertEqual([e.card_id for e in returns], [5, 6])

    def test_multiple_group_min_conflict_is_order_independent(self):
        def build(order):
            tracker = PublicHistoryTracker(seat=0)
            tracker.opp = 1
            tracker.hand_count = 1
            cards = [
                {1: 10, 2: 20},
                {3: 30, 4: 40},
            ]
            for index in order:
                tracker._create_uncertain_group(cards[index], 1, 1, 1)
            tracker._enforce_hand_count(
                {"players": [{"handCount": 0}, {"handCount": 1}]}
            )
            return tracker

        forward = build([0, 1])
        reverse = build([1, 0])

        def bounds(tracker):
            return {
                tuple(sorted(group.candidates)): (
                    group.min_remaining,
                    group.max_remaining,
                )
                for group in tracker.uncertain_hand
            }

        self.assertEqual(bounds(forward), bounds(reverse))
        self.assertEqual(len(bounds(forward)), 2)
        for value in bounds(forward).values():
            self.assertEqual(value, (0, 1))
        self.assertTrue(
            any(event.kind == "hand_count_conflict" for event in forward.events)
        )

    def test_round_reset_and_other_seat_rejection(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(make_obs([move_to_hand(1)], hand_count=1))
        self.assertEqual(len(tracker.summary()["known_hand"]), 1)
        self.assertFalse(
            tracker.update(make_obs([], hand_count=0, your_index=1))
        )
        self.assertTrue(tracker.update(make_obs([], hand_count=0, round_id=2)))
        summary = tracker.summary()
        self.assertEqual(summary["known_hand"], [])
        self.assertEqual(summary["round"], 2)

    def test_deck_return_event(self):
        tracker = PublicHistoryTracker(seat=0)
        log = {
            "type": MOVE_CARD,
            "playerIndex": 1,
            "cardId": 5,
            "serial": 10,
            "fromArea": HAND,
            "toArea": DECK,
        }
        tracker.update(make_obs([log], hand_count=0))
        events = tracker.summary()["events"]
        self.assertEqual(events[0]["kind"], "returned_to_deck")
        self.assertEqual(events[0]["owner"], "opp")


    def test_invalidate_kind_group_is_reduced_by_later_reverse(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(
            make_obs(
                [move_to_hand(10, card_id=5), move_to_hand(11, card_id=5)],
                hand_count=3,
            )
        )
        log_invalidate = {
            "type": MOVE_CARD,
            "playerIndex": 1,
            "cardId": 5,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        log_reverse = {
            "type": MOVE_CARD_REVERSE,
            "playerIndex": 1,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        tracker.update(make_obs([log_invalidate, log_reverse], hand_count=1))
        summary = tracker.summary()
        self.assertEqual(summary["known_hand"], [])
        self.assertEqual(len(summary["uncertain_hand"]), 1)
        group = summary["uncertain_hand"][0]
        self.assertEqual((group["min_remaining"], group["max_remaining"]), (0, 1))

    def test_two_reverse_logs_reduce_existing_group(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.update(
            make_obs([move_to_hand(1), move_to_hand(2)], hand_count=2)
        )
        reverse = {
            "type": MOVE_CARD_REVERSE,
            "playerIndex": 1,
            "fromArea": HAND,
            "toArea": DISCARD,
        }
        tracker.update(make_obs([reverse, reverse], hand_count=1))
        group = tracker.summary()["uncertain_hand"][0]
        self.assertEqual((group["min_remaining"], group["max_remaining"]), (0, 1))

    def test_record_actions_played_counts_and_events(self):
        tracker = PublicHistoryTracker(seat=0, record_actions=True)
        tracker.update(make_obs([move_to_hand(10, card_id=5)], hand_count=1))
        tracker.update(
            make_obs(
                [
                    {
                        "type": PLAY,
                        "playerIndex": 1,
                        "cardId": 5,
                        "serial": 10,
                    }
                ],
                hand_count=0,
            )
        )
        tracker.update(
            make_obs(
                [
                    {
                        "type": ATTACK,
                        "playerIndex": 1,
                        "cardId": 5,
                        "serial": 10,
                        "attackId": 123,
                    }
                ],
                hand_count=0,
            )
        )
        summary = tracker.summary()
        self.assertEqual(summary["played_counts"], {5: 1})
        kinds = [event["kind"] for event in summary["events"]]
        self.assertIn("play", kinds)
        self.assertIn("attack", kinds)

    def test_self_and_blind_deck_return_events(self):
        tracker = PublicHistoryTracker(seat=0)
        logs = [
            {
                "type": MOVE_CARD,
                "playerIndex": 0,
                "cardId": 5,
                "serial": 10,
                "fromArea": HAND,
                "toArea": DECK,
            },
            {
                "type": MOVE_CARD_REVERSE,
                "playerIndex": 1,
                "fromArea": HAND,
                "toArea": DECK,
            },
        ]
        tracker.update(make_obs(logs, hand_count=1))
        events = tracker.summary()["events"]
        self.assertTrue(
            any(
                event["kind"] == "returned_to_deck" and event["owner"] == "self"
                for event in events
            )
        )
        self.assertTrue(
            any(
                event["kind"] == "returned_to_deck_blind"
                and event["owner"] == "opp"
                for event in events
            )
        )

    def test_multiple_groups_hand_count_roundtrip(self):
        tracker = PublicHistoryTracker(seat=0)
        tracker.opp = 1
        tracker.hand_count = 1
        tracker._create_uncertain_group({1: 10, 2: 20}, 1, 1, 1)
        tracker._create_uncertain_group({3: 30, 4: 40}, 1, 1, 1)
        cur = lambda h: {"players": [{"handCount": 0}, {"handCount": h}]}
        tracker._enforce_hand_count(cur(1))
        self.assertTrue(all((g.min_remaining, g.max_remaining) == (0, 1) for g in tracker.uncertain_hand))
        tracker._enforce_hand_count(cur(3))
        self.assertTrue(all(g.min_remaining <= g.max_remaining for g in tracker.uncertain_hand))
        self.assertTrue(all(g.max_remaining == 2 for g in tracker.uncertain_hand))
        tracker._enforce_hand_count(cur(0))
        self.assertEqual(tracker.uncertain_hand, [])

    def test_max_public_hand_zero_means_unlimited(self):
        tracker = PublicHistoryTracker(seat=0, max_public_hand=0)
        tracker.update(
            make_obs(
                [move_to_hand(1), move_to_hand(2), move_to_hand(3)],
                hand_count=3,
            )
        )
        self.assertEqual(len(tracker.summary()["public_to_hand"]), 3)

if __name__ == "__main__":
    unittest.main()
