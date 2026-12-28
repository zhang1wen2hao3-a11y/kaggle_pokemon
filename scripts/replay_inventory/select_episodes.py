import collections
import json
import os

META = "/home/zhang/code/kaggle/kaggle_pokemon/data/replay_meta_scan.jsonl"
OUT_DIR = "/home/zhang/code/kaggle/kaggle_pokemon/data/replay_inventory"
os.makedirs(OUT_DIR, exist_ok=True)
THRESHOLD = 1050
PREFERENCE = ["D_ptcg_replays", "project", "D_kaggle_archive"]

rows = [json.loads(line) for line in open(META, encoding="utf-8")]
public_rows = [r for r in rows if r.get("info_parsed")]
by_episode = collections.defaultdict(list)
for r in public_rows:
    by_episode[r["episode_id"]].append(r)

selected = []
archive_members = []
for episode_id, recs in by_episode.items():
    chosen = None
    for source in PREFERENCE:
        candidates = [r for r in recs if r["source"] == source]
        if candidates:
            chosen = candidates[0]
            break
    if chosen is None:
        chosen = recs[0]
    scores = (chosen.get("score0"), chosen.get("score1"))
    if any(score is not None and score >= THRESHOLD for score in scores):
        selected.append(chosen)
        if chosen["source"] == "D_kaggle_archive":
            archive_members.append(chosen["tar_member"])

selected.sort(key=lambda r: r["episode_id"])
with open(os.path.join(OUT_DIR, "selected_episodes_meta.jsonl"), "w", encoding="utf-8") as fh:
    for rec in selected:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
with open(os.path.join(OUT_DIR, "public_episodes_meta.jsonl"), "w", encoding="utf-8") as fh:
    for episode_id in sorted(by_episode):
        fh.write(json.dumps(by_episode[episode_id][0], ensure_ascii=False) + "\n")
with open(os.path.join(OUT_DIR, "archive_selected_members.txt"), "w", encoding="utf-8") as fh:
    for member in sorted(set(archive_members)):
        fh.write(member + "\n")

print("public unique", len(by_episode))
print("selected", len(selected))
print("selected archive", len(archive_members))
print("selected source", collections.Counter(r["source"] for r in selected))
