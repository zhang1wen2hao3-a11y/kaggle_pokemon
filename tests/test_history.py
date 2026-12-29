import unittest

from bcdataset.history import (
    DECK,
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


if __name__ == "__main__":
    unittest.main()
