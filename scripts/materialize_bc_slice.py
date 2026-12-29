#!/usr/bin/env python3
"""Materialize a small BC slice from by_deck replays.

For each chosen episode this writes one NPZ under ``output_dir`` containing:
  * padded token inputs (content / types / roles / masks / edges)
  * policy action targets as option-token positions + STOP position
  * value target (per-round ±1, plus match-level ±1)
  * prediction-head targets and masks
      - opp_hand (best-effort double-view hand; UNK is card id 0)
      - opp_prize / opp_deck (reconstructed from logs; exact or masked)
      - opp_next_action_type
      - threat (next-turn actual-KO proxy)

The materializer also writes ``frames.jsonl`` and ``manifest.json`` for
inspection.  Hidden labels are never placed in ``content``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bcdataset.deck_info import DeckInfoTracker  # noqa: E402
from bcdataset.history import PublicHistoryTracker  # noqa: E402
from bcdataset.labels import EpisodeLabels  # noqa: E402
from bcdataset.rounds import match_winner, round_winners, rounds_in_steps  # noqa: E402
from bcdataset.tokenizer import CONTENT_DIM, CardCache, tokenize_decision  # noqa: E402

VOCAB_SIZE = 1432
MAX_PICKS = 64


def _load_manifest(path: Path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _load_decklists(path: Path) -> dict[int, dict[int, list[int]]]:
    decks: dict[int, dict[int, list[int]]] = {}
    if not path.exists():
        return decks
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            episode_id = int(rec["episode_id"])
            raw_decks = rec.get("decks") or {}
            decks[episode_id] = {
                int(owner): [int(card_id) for card_id in cards]
                for owner, cards in raw_decks.items()
                if cards
            }
    return decks


def _load_selected(path: Path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        rows[int(rec["episode_id"])] = rec
    return rows


def _counts_to_row(counter: Counter | None, width: int) -> np.ndarray:
    row = np.zeros(width, dtype=np.uint8)
    if counter:
        for card_id, count in counter.items():
            if 0 <= int(card_id) < width:
                row[int(card_id)] = min(255, int(count))
    return row


def _pad_token_frames(frames: list[dict]) -> dict[str, np.ndarray]:
    n = len(frames)
    if not n:
        return {
            "content": np.zeros((0, 0, 0), dtype=np.float32),
            "token_type": np.zeros((0, 0), dtype=np.int64),
            "role": np.zeros((0, 0), dtype=np.int64),
            "mask": np.zeros((0, 0), dtype=bool),
            "option_mask": np.zeros((0, 0), dtype=bool),
            "edge_src": np.zeros((0, 0), dtype=np.int64),
            "edge_dst": np.zeros((0, 0), dtype=np.int64),
            "edge_type": np.zeros((0, 0), dtype=np.int64),
            "edge_mask": np.zeros((0, 0), dtype=bool),
            "stop_index": np.zeros((0,), dtype=np.int64),
        }
    max_len = max(len(f["token_type"]) for f in frames)
    max_edges = max(1, max(len(f["edges"]) for f in frames))
    content = np.zeros((n, max_len, CONTENT_DIM), dtype=np.float32)
    token_type = np.zeros((n, max_len), dtype=np.int64)
    role = np.zeros((n, max_len), dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=bool)
    option_mask = np.zeros((n, max_len), dtype=bool)
    edge_src = np.zeros((n, max_edges), dtype=np.int64)
    edge_dst = np.zeros((n, max_edges), dtype=np.int64)
    edge_type = np.zeros((n, max_edges), dtype=np.int64)
    edge_mask = np.zeros((n, max_edges), dtype=bool)
    stop_index = np.zeros((n,), dtype=np.int64)
    for i, frame in enumerate(frames):
        length = len(frame["token_type"])
        content[i, :length] = frame["content"]
        token_type[i, :length] = frame["token_type"]
        role[i, :length] = frame["role"]
        mask[i, :length] = frame["mask"]
        option_mask[i, :length] = frame["option_mask"]
        edges = frame["edges"]
        if len(edges):
            edge_src[i, : len(edges)] = edges[:, 0]
            edge_dst[i, : len(edges)] = edges[:, 1]
            edge_type[i, : len(edges)] = edges[:, 2]
            edge_mask[i, : len(edges)] = True
        stop_index[i] = int(frame["stop_index"])
    return {
        "content": content,
        "token_type": token_type,
        "role": role,
        "mask": mask,
        "option_mask": option_mask,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_type": edge_type,
        "edge_mask": edge_mask,
        "stop_index": stop_index,
    }


def _history_snapshots(
    steps: list,
    round_id: int,
    selected_seats: list[int],
    decision_keys: set[tuple[int, int]],
    legacy_no_round: bool,
    cache: CardCache | None = None,
    decklists: dict[int, list[int]] | None = None,
) -> dict[tuple[int, int], dict]:
    """Snapshot each selected seat's public history at decision observations."""
    if not decision_keys or not selected_seats:
        return {}
    trackers = {
        seat: PublicHistoryTracker(
            seat=seat,
            record_actions=True,
            supporter_ids=(cache.supporter_ids if cache is not None else set()),
        )
        for seat in selected_seats
    }
    deck_trackers = {
        seat: DeckInfoTracker(
            my_deck=(decklists or {}).get(seat)
        )
        for seat in selected_seats
    }
    snapshots: dict[tuple[int, int], dict] = {}
    max_step = max(step for step, _ in decision_keys)
    for t in range(min(max_step, len(steps) - 1) + 1):
        step = steps[t] or []
        for seat in selected_seats:
            if seat >= len(step):
                continue
            observation = (step[seat] or {}).get("observation") or {}
            cur = observation.get("current")
            if cur is None:
                continue
            if not legacy_no_round:
                try:
                    obs_round = int(cur.get("round"))
                except (TypeError, ValueError):
                    continue
                if obs_round != int(round_id):
                    continue
            trackers[seat].update(observation)
            deck_trackers[seat].update(observation)
        for seat in selected_seats:
            key = (t, seat)
            if key in decision_keys:
                snapshot = trackers[seat].summary()
                snapshot.update(deck_trackers[seat].summary())
                snapshots[key] = snapshot
    return snapshots


def _materialize_episode(
    replay: dict,
    episode_id: int,
    category: str,
    selected_seats: list[int],
    cache: CardCache,
    decklists: dict[int, list[int]] | None = None,
) -> tuple[dict[str, np.ndarray], dict, list[dict]]:
    steps = replay.get("steps") or []
    rounds = rounds_in_steps(steps)
    winners = round_winners(steps, replay.get("rewards") or [])
    # If an old replay has no round field, treat the whole file as one game.
    legacy_no_round = not rounds
    if legacy_no_round:
        rounds = [1]
        winners = {1: match_winner(replay.get("rewards") or [])}
    rewards = list(replay.get("rewards") or [])

    frames: list[dict] = []
    meta_rows: list[dict] = []
    token_frames: list[dict] = []
    action_positions: list[np.ndarray] = []
    action_lengths: list[int] = []
    stop_indices: list[int] = []
    value_values: list[float] = []
    value_masks: list[bool] = []
    match_values: list[float] = []
    match_value_masks: list[bool] = []
    label_hand: list[np.ndarray] = []
    hand_mask: list[bool] = []
    label_prize: list[np.ndarray] = []
    prize_mask: list[bool] = []
    label_deck: list[np.ndarray] = []
    deck_mask: list[bool] = []
    next_types: list[int] = []
    next_mask: list[bool] = []
    threats: list[float] = []
    threat_mask: list[bool] = []
    rounds_per_frame: list[int] = []
    seats_per_frame: list[int] = []
    steps_per_frame: list[int] = []
    turns_per_frame: list[int] = []
    select_types: list[int] = []
    min_counts: list[int] = []
    max_counts: list[int] = []
    n_options_orig: list[int] = []
    n_options_inc: list[int] = []
    skipped: list[dict] = []
    history_stats_agg = {
        "frames_with_history": 0,
        "untrusted_frames": 0,
        "truncated_frames": 0,
        "tokens_before": Counter(),
        "tokens_after": Counter(),
        "tokens_dropped": Counter(),
        "history_member_edges": 0,
        "generator_truncated_frames": 0,
        "generator_caps": Counter(),
        "tracker_pools": Counter(),
    }

    for round_id in rounds:
        oracle = EpisodeLabels(
            replay,
            round_number=None if legacy_no_round else round_id,
            round_winner=None if legacy_no_round else winners.get(round_id),
            include_zero_picks=True,
        )
        decision_keys = {
            (obs_step, seat)
            for obs_step, seat, _obs, _action in oracle.decisions
            if seat in selected_seats
        }
        history_by_key = _history_snapshots(
            steps,
            round_id,
            selected_seats,
            decision_keys,
            legacy_no_round,
            cache,
            decklists,
        )
        for decision_index, (obs_step, seat, obs, action) in enumerate(oracle.decisions):
            if seat not in selected_seats:
                continue
            history_snapshot = history_by_key.get((obs_step, seat))
            tokenized = tokenize_decision(
                obs,
                cache,
                seat,
                history=history_snapshot,
            )
            hstats = tokenized.get("history_stats") or {}
            option_positions = tokenized["option_positions"]
            if len(action) > MAX_PICKS:
                skipped.append(
                    {
                        "round": round_id,
                        "step": obs_step,
                        "seat": seat,
                        "reason": "too_many_picks",
                        "action_len": len(action),
                    }
                )
                continue
            if any(
                not isinstance(a, int)
                or a < 0
                or a >= len(option_positions)
                for a in action
            ):
                skipped.append(
                    {
                        "round": round_id,
                        "step": obs_step,
                        "seat": seat,
                        "reason": "action_outside_included_options",
                        "action": action,
                        "n_options": tokenized["num_options_original"],
                    }
                )
                continue
            labels = oracle.labels_for(decision_index)
            positions = np.full(MAX_PICKS, -1, dtype=np.int64)
            positions[: len(action)] = option_positions[action]
            action_positions.append(positions)
            action_lengths.append(len(action))
            stop_indices.append(int(tokenized["stop_index"]))
            token_frames.append(tokenized)

            value_masks.append(bool(labels["value_mask"]))
            value_values.append(float(labels["value"] if labels["value"] is not None else 0.0))
            raw_reward = rewards[seat] if seat < len(rewards) else None
            if raw_reward is not None:
                try:
                    reward = float(raw_reward)
                except (TypeError, ValueError):
                    reward = None
            else:
                reward = None
            if reward is not None:
                match_values.append(1.0 if reward > 0 else (-1.0 if reward < 0 else 0.0))
                match_value_masks.append(True)
            else:
                match_values.append(0.0)
                match_value_masks.append(False)

            hand = labels["opp_hand"]
            label_hand.append(_counts_to_row(hand, VOCAB_SIZE))
            hand_mask.append(bool(labels["opp_hand_mask"]))
            prize = labels["opp_prize"]
            label_prize.append(_counts_to_row(prize, VOCAB_SIZE))
            prize_mask.append(bool(labels["opp_prize_mask"]))
            deck = labels["opp_deck"]
            label_deck.append(_counts_to_row(deck, VOCAB_SIZE))
            deck_mask.append(bool(labels["opp_deck_mask"]))
            next_types.append(
                int(labels["next_action_type"]) if labels["next_action_mask"] else -1
            )
            next_mask.append(bool(labels["next_action_mask"]))
            threats.append(float(labels["threat"] or 0.0))
            threat_mask.append(bool(labels["threat_mask"]))

            cur = obs.get("current") or {}
            sel = obs.get("select") or {}
            rounds_per_frame.append(round_id)
            seats_per_frame.append(seat)
            steps_per_frame.append(obs_step)
            turns_per_frame.append(int(cur.get("turn") or 0))
            select_types.append(int(sel.get("type") or 0))
            min_counts.append(int(sel.get("minCount") or 0))
            max_counts.append(int(sel.get("maxCount") or 0))
            n_options_orig.append(int(tokenized["num_options_original"]))
            n_options_inc.append(int(len(option_positions)))

            meta_rows.append(
                {
                    "episode_id": episode_id,
                    "category": category,
                    "round": round_id,
                    "seat": seat,
                    "step": obs_step,
                    "turn": int(cur.get("turn") or 0),
                    "select_type": int((obs.get("select") or {}).get("type") or 0),
                    "min_count": int(sel.get("minCount") or 0),
                    "max_count": int(sel.get("maxCount") or 0),
                    "n_options": int(tokenized["num_options_original"]),
                    "n_options_included": int(len(option_positions)),
                    "action": list(action),
                    "action_token_positions": [int(option_positions[a]) for a in action],
                    "value": labels["value"],
                    "value_mask": labels["value_mask"],
                    "opp_hand_mask": labels["opp_hand_mask"],
                    "opp_prize_mask": labels["opp_prize_mask"],
                    "opp_deck_mask": labels["opp_deck_mask"],
                    "next_action_type": labels["next_action_type"],
                    "next_action_mask": labels["next_action_mask"],
                    "threat": labels["threat"],
                    "threat_mask": labels["threat_mask"],
                    "history_trusted": (
                        bool(history_snapshot.get("history_trusted", True))
                        if history_snapshot is not None
                        else None
                    ),
                    "history_content_overlaps": (
                        int(history_snapshot.get("content_overlap_count", 0))
                        if history_snapshot is not None
                        else None
                    ),
                    "history_ambiguous_overlaps": (
                        int(history_snapshot.get("ambiguous_overlap_count", 0))
                        if history_snapshot is not None
                        else None
                    ),
                    "history_tokens_before": int(hstats.get("history_tokens_before", 0)),
                    "history_tokens_after": int(hstats.get("history_tokens_after", 0)),
                    "history_tokens_dropped": int(hstats.get("history_tokens_dropped", 0)),
                    "history_truncated": bool(hstats.get("state_truncated", False)),
                    "history_member_edges": int(hstats.get("history_member_edges", 0)),
                    "history_generator_caps": hstats.get("generator_caps") or {},
                    "history_generator_truncated": bool(
                        hstats.get("generator_truncated", False)
                    ),
                }
            )
            if history_snapshot is not None:
                history_stats_agg["frames_with_history"] += 1
                if not history_snapshot.get("history_trusted", True):
                    history_stats_agg["untrusted_frames"] += 1
            if hstats.get("state_truncated"):
                history_stats_agg["truncated_frames"] += 1
            if hstats.get("generator_truncated"):
                history_stats_agg["generator_truncated_frames"] += 1
            for key in ("tokens_before", "tokens_after", "tokens_dropped"):
                for name, value in (hstats.get(key) or {}).items():
                    history_stats_agg[key][name] += int(value)
            for name, value in (hstats.get("generator_caps") or {}).items():
                history_stats_agg["generator_caps"][name] += int(value)
            for name, value in (hstats.get("tracker_pools") or {}).items():
                history_stats_agg["tracker_pools"][name] += int(value)
            history_stats_agg["history_member_edges"] += int(
                hstats.get("history_member_edges", 0)
            )

    token_arrays = _pad_token_frames(token_frames)
    arrays: dict[str, np.ndarray] = dict(token_arrays)
    arrays.update(
        {
            "episode_id": np.full((len(token_frames),), episode_id, dtype=np.int64),
            "category_id": np.full(
                (len(token_frames),),
                zlib.crc32(category.encode("utf-8")) % 1000000,
                dtype=np.int64,
            ),
            "round": np.asarray(rounds_per_frame, dtype=np.int64),
            "seat": np.asarray(seats_per_frame, dtype=np.int64),
            "step": np.asarray(steps_per_frame, dtype=np.int64),
            "turn": np.asarray(turns_per_frame, dtype=np.int64),
            "select_type": np.asarray(select_types, dtype=np.int64),
            "min_count": np.asarray(min_counts, dtype=np.int64),
            "max_count": np.asarray(max_counts, dtype=np.int64),
            "n_options": np.asarray(n_options_orig, dtype=np.int64),
            "n_options_included": np.asarray(n_options_inc, dtype=np.int64),
            "action_positions": np.asarray(action_positions, dtype=np.int64).reshape(-1, MAX_PICKS),
            "action_length": np.asarray(action_lengths, dtype=np.int64),
            "value": np.asarray(value_values, dtype=np.float32),
            "value_mask": np.asarray(value_masks, dtype=bool),
            "match_value": np.asarray(match_values, dtype=np.float32),
            "match_value_mask": np.asarray(match_value_masks, dtype=bool),
            "opp_hand_counts": np.asarray(label_hand, dtype=np.uint8).reshape(-1, VOCAB_SIZE),
            "opp_hand_mask": np.asarray(hand_mask, dtype=bool),
            "opp_prize_counts": np.asarray(label_prize, dtype=np.uint8).reshape(-1, VOCAB_SIZE),
            "opp_prize_mask": np.asarray(prize_mask, dtype=bool),
            "opp_deck_counts": np.asarray(label_deck, dtype=np.uint8).reshape(-1, VOCAB_SIZE),
            "opp_deck_mask": np.asarray(deck_mask, dtype=bool),
            "opp_next_action_type": np.asarray(next_types, dtype=np.int64),
            "opp_next_action_mask": np.asarray(next_mask, dtype=bool),
            "threat": np.asarray(threats, dtype=np.float32),
            "threat_mask": np.asarray(threat_mask, dtype=bool),
        }
    )
    max_content = defaultdict(int)
    max_ambiguous = defaultdict(int)
    for row in meta_rows:
        key = (row["round"], row["seat"])
        max_content[key] = max(
            max_content[key],
            int(row.get("history_content_overlaps") or 0),
        )
        max_ambiguous[key] = max(
            max_ambiguous[key],
            int(row.get("history_ambiguous_overlaps") or 0),
        )
    untrusted_seat_rounds = {
        (row["round"], row["seat"])
        for row in meta_rows
        if row.get("history_trusted") is False
    }
    history_stats_out = {
        "frames_with_history": history_stats_agg["frames_with_history"],
        "untrusted_frames": history_stats_agg["untrusted_frames"],
        "untrusted_seat_rounds": len(untrusted_seat_rounds),
        "truncated_frames": history_stats_agg["truncated_frames"],
        "content_overlap_batches": sum(max_content.values()),
        "ambiguous_overlap_batches": sum(max_ambiguous.values()),
        "tokens_before": dict(history_stats_agg["tokens_before"]),
        "tokens_after": dict(history_stats_agg["tokens_after"]),
        "tokens_dropped": dict(history_stats_agg["tokens_dropped"]),
        "history_member_edges": history_stats_agg["history_member_edges"],
        "generator_truncated_frames": history_stats_agg["generator_truncated_frames"],
        "generator_caps": dict(history_stats_agg["generator_caps"]),
        "tracker_pools": dict(history_stats_agg["tracker_pools"]),
    }
    info = {
        "episode_id": episode_id,
        "category": category,
        "rounds": rounds,
        "round_winners": {str(k): v for k, v in winners.items()},
        "selected_seats": selected_seats,
        "frames": len(token_frames),
        "skipped": skipped,
        "round_value": {
            str(k): (None if v is None else {str(seat): (1.0 if seat == v else -1.0) for seat in (0, 1)})
            for k, v in winners.items()
        },
        "label_mask_counts": {
            "opp_hand": int(sum(hand_mask)),
            "opp_prize": int(sum(prize_mask)),
            "opp_deck": int(sum(deck_mask)),
            "next_action": int(sum(next_mask)),
            "threat": int(sum(threat_mask)),
            "value": int(sum(value_masks)),
        },
        "history_stats": history_stats_out,
    }
    return arrays, info, meta_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="data/bc_materialize/slice_v0")
    ap.add_argument("--manifest", default="data/replay_inventory/by_deck_manifest.tsv")
    ap.add_argument(
        "--selected-meta", default="data/replay_inventory/selected_episodes_meta.jsonl"
    )
    ap.add_argument("--cache", default="data/card_cache/cache.npz")
    ap.add_argument(
        "--decklists",
        default="data/replay_inventory/deck_lists_selected.jsonl",
    )
    ap.add_argument("--episodes-per-category", type=int, default=1)
    ap.add_argument("--categories", default="")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = CardCache.load(args.cache)
    manifest = _load_manifest(Path(args.manifest))
    selected = _load_selected(Path(args.selected_meta))
    decklists = _load_decklists(Path(args.decklists))
    wanted = set(filter(None, (x.strip() for x in args.categories.split(","))))

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in manifest:
        if wanted and row["category"] not in wanted:
            continue
        by_category[row["category"]].append(row)

    chosen: dict[str, list[dict]] = {}
    for category, rows in sorted(by_category.items()):
        rows = sorted(rows, key=lambda r: int(r["episode_id"]))
        chosen[category] = rows[: args.episodes_per_category]

    manifest_out = {
        "output_dir": str(out_dir),
        "cache": args.cache,
        "episodes_per_category": args.episodes_per_category,
        "categories": sorted(chosen),
        "episodes": [],
        "failures": [],
    }
    total_frames = 0
    failures: list[dict] = []
    frames_path = out_dir / "frames.jsonl"
    failures_path = out_dir / "failures.jsonl"
    failures_path.write_text("", encoding="utf-8")
    with open(frames_path, "w", encoding="utf-8") as frames_fh:
        for category, rows in chosen.items():
            for row in rows:
                episode_id = int(row["episode_id"])
                path = Path(row["new_path"])
                try:
                    meta = selected[episode_id]
                    selected_seats = [
                        seat
                        for seat in (0, 1)
                        if meta.get(f"score{seat}") is not None
                        and float(meta[f"score{seat}"]) >= 1050
                    ]
                    replay = json.loads(path.read_text(encoding="utf-8"))
                    arrays, info, meta_rows = _materialize_episode(
                        replay,
                        episode_id,
                        category,
                        selected_seats,
                        cache,
                        decklists.get(episode_id) or {},
                    )
                    out_path = out_dir / f"episode_{episode_id}.npz"
                    np.savez_compressed(out_path, **arrays)
                except Exception as exc:  # keep the bulk run going
                    failure = {
                        "episode_id": episode_id,
                        "category": category,
                        "path": str(path),
                        "error": repr(exc),
                    }
                    failures.append(failure)
                    with open(failures_path, "a", encoding="utf-8") as fail_fh:
                        fail_fh.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    print(
                        f"FAILED {category} episode={episode_id}: {exc!r}",
                        flush=True,
                    )
                    continue
                info["path"] = str(path)
                info["npz"] = str(out_path)
                manifest_out["episodes"].append(info)
                for meta_row in meta_rows:
                    frames_fh.write(json.dumps(meta_row, ensure_ascii=False) + "\n")
                frames_fh.flush()
                total_frames += len(meta_rows)
                print(
                    f"{category} episode={episode_id} seats={selected_seats} "
                    f"frames={len(meta_rows)} rounds={info['rounds']}",
                    flush=True,
                )

    history_totals = {
        "frames_with_history": 0,
        "untrusted_frames": 0,
        "untrusted_seat_rounds": 0,
        "truncated_frames": 0,
        "content_overlap_batches": 0,
        "ambiguous_overlap_batches": 0,
        "tokens_before": Counter(),
        "tokens_after": Counter(),
        "tokens_dropped": Counter(),
        "history_member_edges": 0,
        "generator_truncated_frames": 0,
        "generator_caps": Counter(),
        "tracker_pools": Counter(),
    }
    for episode_info in manifest_out["episodes"]:
        hs = episode_info.get("history_stats") or {}
        for key in (
            "frames_with_history",
            "untrusted_frames",
            "untrusted_seat_rounds",
            "truncated_frames",
            "content_overlap_batches",
            "ambiguous_overlap_batches",
            "history_member_edges",
            "generator_truncated_frames",
        ):
            history_totals[key] += int(hs.get(key, 0))
        for key in ("tokens_before", "tokens_after", "tokens_dropped"):
            for name, value in (hs.get(key) or {}).items():
                history_totals[key][name] += int(value)
        for name, value in (hs.get("generator_caps") or {}).items():
            history_totals["generator_caps"][name] += int(value)
        for name, value in (hs.get("tracker_pools") or {}).items():
            history_totals["tracker_pools"][name] += int(value)
    manifest_out["history_stats"] = {
        **{
            key: history_totals[key]
            for key in (
                "frames_with_history",
                "untrusted_frames",
                "untrusted_seat_rounds",
                "truncated_frames",
                "content_overlap_batches",
                "ambiguous_overlap_batches",
                "history_member_edges",
                "generator_truncated_frames",
            )
        },
        "tokens_before": dict(history_totals["tokens_before"]),
        "tokens_after": dict(history_totals["tokens_after"]),
        "tokens_dropped": dict(history_totals["tokens_dropped"]),
        "generator_caps": dict(history_totals["generator_caps"]),
        "tracker_pools": dict(history_totals["tracker_pools"]),
    }
    manifest_out["failures"] = failures
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"total frames {total_frames} -> {out_dir} failures={len(failures)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
