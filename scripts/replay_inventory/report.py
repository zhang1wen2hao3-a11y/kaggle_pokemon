import collections
import json
import os
import statistics
import unicodedata

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
META = os.path.join(ROOT, "data/replay_meta_scan.jsonl")
SELECTED = os.path.join(ROOT, "data/replay_inventory/selected_episodes_meta.jsonl")
PARSED = os.path.join(ROOT, "data/replay_inventory/parsed_selected.jsonl")
OUT = os.path.join(ROOT, "data/replay_inventory/summary.json")
THRESHOLD = 1050
RATING_CSV = "/home/zhang/code/kaggle/the-pokemon-company/data/leaderboard/the-pokemon-company-ptcg-ai-battle-challenge-playground-publicleaderboard-2026-12-27T02:01:41.csv"

rows = [json.loads(l) for l in open(META, encoding="utf-8")]
public = [r for r in rows if r.get("info_parsed")]
nonpublic = [r for r in rows if not r.get("info_parsed")]

by_ep = collections.defaultdict(list)
for r in public:
    by_ep[r["episode_id"]].append(r)

# unique public episodes -> chosen record (same preference as selection)
PREFERENCE = ["D_ptcg_replays", "project", "D_kaggle_archive"]
chosen = {}
for ep, recs in by_ep.items():
    rec = None
    for src in PREFERENCE:
        cand = [x for x in recs if x["source"] == src]
        if cand:
            rec = cand[0]
            break
    chosen[ep] = rec or recs[0]

# rating availability
seat_known = seat_rated = 0
teams = set()
missing = collections.Counter()
per_source_available = collections.defaultdict(lambda: [0, 0])
for ep, rec in chosen.items():
    for team, score in zip((rec.get("team0"), rec.get("team1")), (rec.get("score0"), rec.get("score1"))):
        if not team:
            continue
        teams.add(team)
        seat_known += 1
        ok = score is not None
        if ok:
            seat_rated += 1
        else:
            missing[team] += 1
        per_source_available[rec["source"]][0] += int(ok)
        per_source_available[rec["source"]][1] += 1
for team in missing:
    teams.discard(team)
# teams is set of known names; recompute total unique names separately
all_teams = set()
for rec in chosen.values():
    for t in (rec.get("team0"), rec.get("team1")):
        if t:
            all_teams.add(t)

# selected data
selected_meta = {r["episode_id"]: r for r in map(json.loads, open(SELECTED, encoding="utf-8"))}
parsed = {r["episode_id"]: r for r in map(json.loads, open(PARSED, encoding="utf-8"))}
sel_eps = len(selected_meta)
sel_eps_both = sum(1 for r in selected_meta.values() if (r.get("score0") or 0) >= THRESHOLD and (r.get("score1") or 0) >= THRESHOLD)
sel_eps_one = sel_eps - sel_eps_both

frames = 0
perspectives = 0
frames_both_seats = 0
decks_selected = set()
decks_any_seat = set()
missing_deck = 0
source_frames = collections.Counter()
source_persp = collections.Counter()
source_decks = collections.defaultdict(set)
frames_list = []
for ep, rec in selected_meta.items():
    p = parsed.get(ep)
    if not p or p.get("error"):
        continue
    counts = p.get("decisions") or [0, 0]
    frames_both_seats += sum(counts)
    dks = p.get("decks") or {}
    for seat in (0, 1):
        sc = rec.get(f"score{seat}")
        if sc is None or sc < THRESHOLD:
            continue
        perspectives += 1
        c = counts[seat] if seat < len(counts) else 0
        frames += c
        frames_list.append(c)
        source_frames[rec["source"]] += c
        source_persp[rec["source"]] += 1
        d = dks.get(str(seat))
        if d:
            decks_selected.add(d)
            source_decks[rec["source"]].add(d)
        else:
            missing_deck += 1
    for seat in (0, 1):
        d = dks.get(str(seat))
        if d:
            decks_any_seat.add(d)

thresholds = {}
for th in (1000, 1050, 1100, 1200, 1300):
    eps = seats = 0
    for ep, rec in chosen.items():
        hit = False
        for seat in (0, 1):
            sc = rec.get(f"score{seat}")
            if sc is not None and sc >= th:
                seats += 1
                hit = True
        if hit:
            eps += 1
    thresholds[str(th)] = {"episodes": eps, "perspectives": seats}

summary = {
    "rating_table": RATING_CSV,
    "threshold": THRESHOLD,
    "raw_records": len(rows),
    "public_replay_records": len(public),
    "nonpublic_replay_records": len(nonpublic),
    "unique_public_episodes": len(chosen),
    "public_duplicate_records": len(public) - len(chosen),
    "selection": {
        "episodes": sel_eps,
        "episodes_both_perspectives": sel_eps_both,
        "episodes_one_perspective": sel_eps_one,
        "perspectives": perspectives,
        "frames": frames,
        "frames_if_both_seats_of_selected_episodes": frames_both_seats,
        "mean_frames_per_perspective": frames / perspectives if perspectives else 0,
        "median_frames_per_perspective": statistics.median(frames_list) if frames_list else 0,
        "unique_decks_selected_perspectives": len(decks_selected),
        "unique_decks_any_seat_in_selected_episodes": len(decks_any_seat),
        "selected_perspectives_missing_deck": missing_deck,
    },
    "rating_availability": {
        "known_team_seats": seat_known,
        "rated_team_seats": seat_rated,
        "coverage": seat_rated / seat_known if seat_known else 0,
        "missing_seats": seat_known - seat_rated,
        "missing_team_names": len(missing),
        "known_team_names": len(all_teams),
    },
    "thresholds": thresholds,
    "by_source": {
        src: {
            "frames": source_frames[src],
            "perspectives": source_persp[src],
            "decks_selected": len(source_decks[src]),
            "rating_coverage": (per_source_available[src][0] / per_source_available[src][1]) if per_source_available[src][1] else 0,
        }
        for src in ("D_ptcg_replays", "D_kaggle_archive", "project")
    },
    "missing_ratings_top": missing.most_common(40),
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)

with open(os.path.join(ROOT, "data/replay_inventory/missing_ratings.tsv"), "w", encoding="utf-8") as fh:
    fh.write("team\tseats\n")
    for name, n in sorted(missing.items(), key=lambda kv: (-kv[1], kv[0])):
        fh.write(f"{name}\t{n}\n")

print(json.dumps(summary, ensure_ascii=False, indent=2))
