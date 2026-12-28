import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
PLAN = os.path.join(ROOT, "data/replay_inventory/reorg_plan.tsv")
META = os.path.join(ROOT, "data/replay_meta_scan.jsonl")
MOVE_MANIFEST = os.path.join(ROOT, "data/replay_inventory/moved_manifest.tsv")
BY_DECK = "/mnt/d/ptcg_replays/by_deck"
BACKUP = "/mnt/d/ptcg_replays/by_deck_lowscore_20261228"
ARCHIVE_STAGE = "/tmp/replay_archive_selected"
CATEGORIES = [
    "Grimmsnarl",
    "Dragapult",
    "Alakazam",
    "Lopunny+Froslass",
    "Ogerpon+Hydrapple",
    "MegaLucario",
    "Slowking",
    "Kang+Cornerstone",
    "Lopunny+Clefairy",
    "Kang+RagingBolt",
    "TealOgerpon",
    "Lopunny+Dudunsparce",
    "Kang+Crustle",
    "Blaziken",
    "Zoroark",
    "Shuppet+Dhelmise",
    "Beldum+Metang",
    "Other",
]
CATEGORY_SET = set(CATEGORIES)


def load_plan():
    with open(PLAN, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_meta_by_episode():
    by = defaultdict(list)
    for line in open(META, encoding="utf-8"):
        rec = json.loads(line)
        if rec.get("info_parsed"):
            by[rec["episode_id"]].append(rec)
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    plan = load_plan()
    meta_by_ep = load_meta_by_episode()
    if os.path.exists(BACKUP):
        raise SystemExit(f"backup dir already exists: {BACKUP}")
    for category in CATEGORIES:
        os.makedirs(os.path.join(BY_DECK, category), exist_ok=True)

    moves = []
    duplicate_deletes = set()
    missing = []
    for row in plan:
        ep = int(row["episode_id"])
        category = row["category"]
        source = row["source"]
        original = row["original_path_or_member"]
        tar_member = row["tar_member"]
        if source == "D_kaggle_archive":
            src = os.path.join(ARCHIVE_STAGE, tar_member or original)
        else:
            src = original
        if not os.path.exists(src):
            missing.append((ep, source, src))
            continue
        target = os.path.join(BY_DECK, category, os.path.basename(src))
        moves.append((ep, category, source, src, target))
        for rec in meta_by_ep.get(ep, []):
            p = rec.get("path")
            if rec["source"] in ("D_ptcg_replays", "project") and p and p != src:
                duplicate_deletes.add(p)

    print("plan rows", len(plan), "moves", len(moves), "missing", len(missing), "duplicates_to_delete", len(duplicate_deletes))
    missing_cats = Counter(row["category"] for row in plan)
    for category in CATEGORIES:
        print(f"{missing_cats[category]:5d} {category}")
    if missing:
        print("missing examples", missing[:10], file=sys.stderr)
    if not args.execute:
        print("DRY RUN; pass --execute to move")
        return

    with open(MOVE_MANIFEST, "w", encoding="utf-8") as fh:
        fh.write("episode_id\tcategory\tsource\told_path\tnew_path\tduplicates_deleted\n")
        for ep, category, source, src, target in moves:
            if os.path.exists(target):
                raise SystemExit(f"target exists: {target}")
            shutil.move(src, target)
            fh.write(f"{ep}\t{category}\t{source}\t{src}\t{target}\n")

    # Delete local duplicate copies of selected episodes (archive tar is untouched).
    deleted = 0
    for path in sorted(duplicate_deletes):
        if os.path.exists(path):
            os.remove(path)
            deleted += 1
    print("moved", len(moves), "deleted_duplicate_files", deleted)

    # Preserve the old, non-selected by_deck contents outside by_deck.
    os.makedirs(BACKUP, exist_ok=True)
    moved_old = 0
    for name in os.listdir(BY_DECK):
        if name in CATEGORY_SET:
            continue
        shutil.move(os.path.join(BY_DECK, name), os.path.join(BACKUP, name))
        moved_old += 1
    print("moved old by_deck entries to", BACKUP, "count", moved_old)

    shutil.rmtree(ARCHIVE_STAGE, ignore_errors=True)
    print("remaining by_deck entries:")
    for name in sorted(os.listdir(BY_DECK)):
        n = len(os.listdir(os.path.join(BY_DECK, name))) if os.path.isdir(os.path.join(BY_DECK, name)) else -1
        print(f"  {name}  {n}")


if __name__ == "__main__":
    main()
