#!/usr/bin/env python3
"""Dry-run statistics for the visualize-based BC auxiliary materialization.

The script scans replay files listed in a TSV manifest and emits one JSON object
per replay.  It follows the v2 plan:

* policy decisions come from steps: action@t answers obs@(t-1);
* visualize frames are matched by full public state + select content, not index;
* the hidden state for a decision is visualize[i-1].current;
* labels are checked with public counters, own-hand identity, and per-head
  hand/prize/deck invariants.

It is a statistics tool only: it does not write BC samples.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bcdataset.replay import iter_decisions, iter_zero_pick_decisions  # noqa: E402


def _canon(value):
    if isinstance(value, dict):
        return tuple(sorted((str(k), _canon(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_canon(v) for v in value)
    return value


def _card_key(card):
    if not isinstance(card, dict) or card.get("id") is None:
        return None
    return (card.get("id"), card.get("serial"))


def _card_list(cards):
    return tuple(_card_key(c) for c in (cards or []) if isinstance(c, dict))


def _real_card_list(cards):
    return isinstance(cards, list) and all(
        isinstance(c, dict) and c.get("id") is not None for c in cards
    )


def _pokemon(mon):
    if not isinstance(mon, dict):
        return None
    return (
        mon.get("id"),
        mon.get("hp"),
        mon.get("maxHp"),
        _card_list(mon.get("energyCards")),
        _card_list(mon.get("tools")),
        _card_list(mon.get("preEvolution")),
        mon.get("appearThisTurn"),
    )


def _player_public(player):
    if not isinstance(player, dict):
        return None
    return (
        tuple(_pokemon(m) for m in (player.get("active") or [])),
        tuple(_pokemon(m) for m in (player.get("bench") or [])),
        tuple(sorted(_card_list(player.get("discard")))),
        player.get("handCount"),
        player.get("deckCount"),
        len(player.get("prize") or []),
        bool(player.get("asleep")),
        bool(player.get("burned")),
        bool(player.get("poisoned")),
        bool(player.get("paralyzed")),
        bool(player.get("confused")),
    )


def _public_fp(cur):
    cur = cur or {}
    stadium = tuple(
        (c.get("id"), c.get("playerIndex"))
        for c in (cur.get("stadium") or [])
        if isinstance(c, dict)
    )
    return (
        cur.get("yourIndex"),
        cur.get("turn"),
        cur.get("turnActionCount"),
        cur.get("firstPlayer"),
        stadium,
        tuple(_player_public(p) for p in (cur.get("players") or [])),
    )


def _public_counts(cur):
    return tuple(
        (
            p.get("handCount"),
            p.get("deckCount"),
            len(p.get("prize") or []),
            len(p.get("active") or []),
            len(p.get("bench") or []),
            len(p.get("discard") or []),
        )
        for p in ((cur or {}).get("players") or [])
    )


def _obs_sig(obs):
    obs = obs or {}
    cur = obs.get("current") or {}
    sel = obs.get("select") or {}
    # ``round`` is excluded: observation round and visualize round can differ by
    # one.  We still record the mismatch separately for the final audit.
    return (_public_fp(cur), _canon(sel))


def _unwrap_action(action):
    if isinstance(action, dict):
        for key in ("selected", "action", "act"):
            if key in action:
                return _unwrap_action(action[key])
        return None
    if isinstance(action, int):
        return [action]
    return action


def _legal(action, select):
    """Host contract: count range, in-range indices, no duplicate picks."""
    if not isinstance(action, list):
        return False, "not_list"
    if not isinstance(select, dict):
        return False, "no_select"
    options = select.get("option") or []
    lo = int(select.get("minCount") or 0)
    hi = int(select.get("maxCount") or 0)
    if not (lo <= len(action) <= hi):
        return False, "count_range"
    if len(set(action)) != len(action):
        return False, "duplicate"
    for index in action:
        if not isinstance(index, int) or index < 0 or index >= len(options):
            return False, "index_range"
    return True, "ok"


def _find_visualize(steps):
    for step in steps:
        for ent in step or []:
            if ent and ent.get("visualize") is not None:
                return ent["visualize"]
    return None


def scan_replay(replay):
    steps = replay.get("steps") or []
    vis = _find_visualize(steps)
    out = Counter()
    out["replays"] = 1
    out["n_steps"] = len(steps)
    if vis is None:
        out["no_visualize"] = 1
        out["step_decisions"] = sum(1 for _ in iter_decisions(steps))
        out["step_zero_candidates"] = sum(1 for _ in iter_zero_pick_decisions(steps))
        return out, {}

    vis = list(vis)
    out["has_visualize"] = 1
    out["n_vis"] = len(vis)
    out["vis_len_diff"] = int(len(vis) != len(steps))

    vis_none = []
    vis_empty = []
    vis_nonempty = []
    by_sig = defaultdict(list)
    vis_legality = Counter()
    for i, frame in enumerate(vis):
        selected = _unwrap_action(frame.get("selected"))
        if selected is None:
            vis_none.append(i)
        elif selected == []:
            vis_empty.append(i)
        elif isinstance(selected, list):
            vis_nonempty.append(i)
        else:
            vis_none.append(i)
        obs = frame.get("obs") or {}
        if selected is not None:
            legal, reason = _legal(selected, obs.get("select") or {})
            vis_legality[reason] += 1
            if reason == "ok":
                out["vis_selected_legal"] += 1
        # Frames with selected=None are not decisions; do not let them create
        # an ambiguity candidate pool for policy rows.
        if selected is not None:
            by_sig[_obs_sig(obs)].append((i, selected))
    out["vis_selected_none"] = len(vis_none)
    out["vis_selected_empty"] = len(vis_empty)
    out["vis_selected_nonempty"] = len(vis_nonempty)
    out["vis_selected_checked"] = sum(vis_legality.values())
    for key, value in vis_legality.items():
        if key != "ok":
            out[f"vis_selected_invalid_{key}"] += value

    # All step observations (including selects that never get a non-empty
    # action) are useful for checking whether visualize contains zero-pick
    # decisions absent from iter_decisions.
    step_sig = defaultdict(list)
    for t in range(1, len(steps)):
        for j, ent in enumerate(steps[t] or []):
            if not ent or j >= len(steps[t - 1] or []):
                continue
            obs = (steps[t - 1][j] or {}).get("observation") or {}
            if obs.get("select") is not None:
                step_sig[_obs_sig(obs)].append((t - 1, j))

    # Count zero-pick visualize frames that correspond to a select in steps.
    empty_with_step = 0
    empty_min0 = 0
    for i in vis_empty:
        sig = _obs_sig(vis[i].get("obs") or {})
        matches = step_sig.get(sig, [])
        if matches:
            empty_with_step += 1
            for t, j in matches:
                select = ((steps[t] or [{}] * 2)[j] or {}).get("observation", {}).get("select") or {}
                if int(select.get("minCount") or 0) == 0:
                    empty_min0 += 1
                    break
    out["vis_empty_with_step_obs"] = empty_with_step
    out["vis_empty_min0"] = empty_min0

    decisions = list(iter_decisions(steps))
    zero_decisions = list(iter_zero_pick_decisions(steps))
    out["step_decisions"] = len(decisions)
    out["step_zero_candidates"] = len(zero_decisions)

    # ---- policy/non-empty decisions ----
    for obs_step, seat, obs, action in decisions:
        action = _unwrap_action(action)
        sel = obs.get("select") or {}
        legal, reason = _legal(action, sel)
        out["step_action_checked"] += 1
        if legal:
            out["step_action_legal"] += 1
        else:
            out[f"step_action_invalid_{reason}"] += 1

        sig = _obs_sig(obs)
        candidates = by_sig.get(sig, [])
        out[f"match_candidates_{min(len(candidates), 3)}"] += 1
        if len(candidates) == 1:
            index = candidates[0][0]
            out["match_unique_content"] += 1
            if candidates[0][1] != action:
                out["unique_selected_mismatch"] += 1
            else:
                out["unique_selected_match"] += 1
        elif len(candidates) > 1:
            ties = [i for i, selected in candidates if selected == action]
            if len(ties) == 1:
                index = ties[0]
                out["match_resolved_by_selected"] += 1
            else:
                out["match_ambiguous"] += 1
                continue
        else:
            out["match_unmatched"] += 1
            continue

        out["match_any"] += 1
        if index == 0:
            out["matched_index_zero"] += 1
            continue
        pre = (vis[index - 1].get("current") or {})
        cur = obs.get("current") or {}
        out["pre_state_exists"] += 1
        is_turn0 = int(cur.get("turn") or 0) == 0
        if int(cur.get("turn") or 0) == 0:
            out["matched_turn0"] += 1
        if _public_counts(pre) == _public_counts(cur):
            out["public_counts_match"] += 1
        else:
            out["public_counts_mismatch"] += 1
            out["public_counts_mismatch_turn0" if is_turn0 else "public_counts_mismatch_nonsetup"] += 1
        if _public_fp(pre) == _public_fp(cur):
            out["public_state_match"] += 1
        else:
            out["public_state_mismatch"] += 1
            out["public_state_mismatch_turn0" if is_turn0 else "public_state_mismatch_nonsetup"] += 1
        if int(cur.get("round") or 0) == int(pre.get("round") or 0):
            out["round_match"] += 1
        else:
            out["round_mismatch"] += 1

        pre_players = pre.get("players") or []
        cur_players = cur.get("players") or []
        if len(pre_players) == 2 and len(cur_players) == 2:
            own_pre = pre_players[seat].get("hand")
            own_cur = cur_players[seat].get("hand")
            if _real_card_list(own_pre) and _real_card_list(own_cur):
                if tuple(sorted(card_key for card_key in (_card_key(c) for c in own_pre))) == tuple(
                    sorted(card_key for card_key in (_card_key(c) for c in own_cur))
                ):
                    out["own_hand_match"] += 1
                else:
                    out["own_hand_mismatch"] += 1
            else:
                out["own_hand_missing_or_invalid"] += 1

            opp = 1 - seat
            obs_opp = cur_players[opp]
            state_opp = pre_players[opp]
            hand = state_opp.get("hand")
            prize = state_opp.get("prize")
            deck = state_opp.get("deck")
            out["opp_hand_valid_len"] += int(
                _real_card_list(hand)
                and len(hand) == int(obs_opp.get("handCount") or 0)
            )
            out["opp_prize_valid_len"] += int(
                _real_card_list(prize)
                and len(prize) == len(obs_opp.get("prize") or [])
            )
            out["opp_deck_valid_len"] += int(
                _real_card_list(deck)
                and len(deck) == int(obs_opp.get("deckCount") or 0)
            )
            out["opp_hand_invalid"] += int(
                not (
                    _real_card_list(hand)
                    and len(hand) == int(obs_opp.get("handCount") or 0)
                )
            )
            out["opp_prize_invalid"] += int(
                not (
                    _real_card_list(prize)
                    and len(prize) == len(obs_opp.get("prize") or [])
                )
            )
            out["opp_deck_invalid"] += int(
                not (
                    _real_card_list(deck)
                    and len(deck) == int(obs_opp.get("deckCount") or 0)
                )
            )

    # ---- zero-pick candidates from steps ----
    for obs_step, seat, obs, action in zero_decisions:
        action = _unwrap_action(action)
        legal, reason = _legal(action, obs.get("select") or {})
        out["zero_action_checked"] += 1
        if legal:
            out["zero_action_legal"] += 1
        else:
            out[f"zero_action_invalid_{reason}"] += 1
        sig = _obs_sig(obs)
        candidates = by_sig.get(sig, [])
        out[f"zero_match_candidates_{min(len(candidates), 3)}"] += 1
        if len(candidates) == 1:
            index = candidates[0][0]
            out["zero_match_unique_content"] += 1
            if candidates[0][1] == action:
                out["zero_selected_match"] += 1
            else:
                out["zero_selected_mismatch"] += 1
        elif len(candidates) > 1:
            ties = [i for i, selected in candidates if selected == action]
            if len(ties) == 1:
                index = ties[0]
                out["zero_match_resolved_by_selected"] += 1
            else:
                out["zero_match_ambiguous"] += 1
                continue
        else:
            out["zero_match_unmatched"] += 1
            continue
        out["zero_match_any"] += 1
        if index == 0:
            out["zero_matched_index_zero"] += 1
            continue
        pre = (vis[index - 1].get("current") or {})
        cur = obs.get("current") or {}
        out["zero_pre_state_exists"] += 1
        is_turn0 = int(cur.get("turn") or 0) == 0
        if int(cur.get("turn") or 0) == 0:
            out["zero_matched_turn0"] += 1
        if _public_counts(pre) == _public_counts(cur):
            out["zero_public_counts_match"] += 1
        else:
            out["zero_public_counts_mismatch"] += 1
            out["zero_public_counts_mismatch_turn0" if is_turn0 else "zero_public_counts_mismatch_nonsetup"] += 1
        if _public_fp(pre) == _public_fp(cur):
            out["zero_public_state_match"] += 1
        else:
            out["zero_public_state_mismatch"] += 1
            out["zero_public_state_mismatch_turn0" if is_turn0 else "zero_public_state_mismatch_nonsetup"] += 1

    examples = {
        "n_vis": len(vis),
        "vis_none": len(vis_none),
        "vis_empty": len(vis_empty),
    }
    return out, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    manifest = Path(args.manifest)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"))) for line in lines[1:]]
    if args.limit:
        rows = rows[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            record = {
                "episode_id": int(row["episode_id"]),
                "category": row.get("category"),
            }
            try:
                replay = json.loads(Path(row["new_path"]).read_text(encoding="utf-8"))
                stats, _ = scan_replay(replay)
                record.update({k: int(v) for k, v in stats.items()})
            except Exception as exc:  # keep scanning the corpus
                record["error"] = repr(exc)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
