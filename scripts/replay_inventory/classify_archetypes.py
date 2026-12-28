import csv
import glob
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
POOL_ROOT = "/home/zhang/code/kaggle/the-pokemon-company/decks"
CARD_CSV = "/home/zhang/code/kaggle/the-pokemon-company/port_repo/data/EN_Card_Data.csv"
SELECTED = os.path.join(ROOT, "data/replay_inventory/selected_episodes_meta.jsonl")
DECKS = os.path.join(ROOT, "data/replay_inventory/deck_lists_selected.jsonl")
PLAN = os.path.join(ROOT, "data/replay_inventory/reorg_plan.tsv")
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

card_name = {}
for r in csv.DictReader(open(CARD_CSV, encoding="utf-8-sig")):
    try:
        card_name[int(r["Card ID"])] = r["Card Name"]
    except Exception:
        pass


def norm(text):
    return unicodedata.normalize("NFKC", str(text)).replace("’", "'").strip()


known_by_list = defaultdict(set)
for p in glob.glob(os.path.join(POOL_ROOT, "pool_field", "*.csv")) + glob.glob(os.path.join(POOL_ROOT, "pool_final", "*.csv")) + glob.glob(os.path.join(POOL_ROOT, "top", "*.csv")):
    try:
        ids = tuple(sorted(int(x) for x in open(p) if x.strip()))
    except Exception:
        continue
    base = os.path.basename(p)[:-4]
    base = re.sub(r"__[0-9a-f]+$", "", base)
    base = re.sub(r"^top__", "", base)
    known_by_list[ids].add(base)


def classify(deck):
    counts = Counter(norm(card_name.get(int(i), "?")) for i in deck)

    def has(name):
        return counts[norm(name)] > 0

    if has("Alakazam"):
        return "Alakazam"
    if has("Slowking"):
        return "Slowking"
    if has("Marnie's Grimmsnarl ex"):
        return "Grimmsnarl"
    if has("Mega Lucario ex"):
        return "MegaLucario"

    # Dragapult variants: Blaziken partner is the separate Blaziken class;
    # keep Dragapult priority over Mega Lopunny tech cards.
    if has("Dragapult ex"):
        if has("Blaziken ex") or has("Blaziken"):
            return "Blaziken"
        return "Dragapult"

    if has("Hydrapple ex"):
        return "Ogerpon+Hydrapple"
    if has("Teal Mask Ogerpon ex"):
        return "TealOgerpon"
    if has("Mega Lopunny ex"):
        if has("Lillie's Clefairy ex"):
            return "Lopunny+Clefairy"
        if counts["Mega Froslass ex"] >= 2:
            return "Lopunny+Froslass"
        if has("Dudunsparce") or has("Dudunsparce ex") or has("Dunsparce"):
            return "Lopunny+Dudunsparce"
        if has("Mega Froslass ex"):
            return "Lopunny+Froslass"
        return "Other"
    if has("Mega Kangaskhan ex"):
        if has("Cornerstone Mask Ogerpon ex"):
            return "Kang+Cornerstone"
        if has("Raging Bolt ex"):
            return "Kang+RagingBolt"
        if has("Crustle"):
            return "Kang+Crustle"
        return "Other"
    if has("Blaziken ex") or has("Blaziken"):
        return "Blaziken"
    if has("N's Zoroark ex"):
        return "Zoroark"
    if has("Shuppet") or has("Banette") or has("Dhelmise"):
        return "Shuppet+Dhelmise"
    if has("Beldum") or has("Metang"):
        return "Beldum+Metang"
    return "Other"


def main():
    selected = {r["episode_id"]: r for r in map(json.loads, open(SELECTED, encoding="utf-8"))}
    deck_rows = {r["episode_id"]: r for r in map(json.loads, open(DECKS, encoding="utf-8"))}
    counts = Counter()
    other_names = Counter()
    rows = []
    for ep, meta in selected.items():
        candidates = [
            (meta.get(f"score{seat}"), seat)
            for seat in (0, 1)
            if meta.get(f"score{seat}") is not None and meta.get(f"score{seat}") >= 1050
        ]
        if not candidates:
            continue
        candidates.sort(reverse=True)
        primary_score, primary_seat = candidates[0]
        row = deck_rows.get(ep) or {}
        deck = row.get("decks", {}).get(str(primary_seat))
        cls = classify(deck) if deck else "Other"
        counts[cls] += 1
        if cls == "Other":
            names = known_by_list.get(tuple(sorted(int(x) for x in deck))) if deck else None
            other_names[",".join(sorted(names)) if names else "<unknown>"] += 1
        rows.append(
            (
                ep,
                primary_seat,
                meta.get(f"team{primary_seat}") or "",
                primary_score,
                cls,
                meta["source"],
                meta.get("path") or meta.get("tar_member") or "",
                meta.get("team0") or "",
                meta.get("score0") if meta.get("score0") is not None else "",
                meta.get("team1") or "",
                meta.get("score1") if meta.get("score1") is not None else "",
                row.get("path") or "",
                row.get("tar_member") or "",
            )
        )
    with open(PLAN, "w", encoding="utf-8") as fh:
        fh.write(
            "episode_id\tprimary_seat\tprimary_team\tprimary_score\tcategory\tsource\toriginal_path_or_member\tteam0\tscore0\tteam1\tscore1\tparse_path\ttar_member\n"
        )
        for row in sorted(rows):
            fh.write("\t".join(map(str, row)) + "\n")
    print("classified episodes", len(rows))
    for name in CATEGORIES:
        print(f"{counts[name]:5d}  {name}")
    print("\nOther top known deck names:")
    for name, n in other_names.most_common(40):
        print(f"{n:5d}  {name}")


if __name__ == "__main__":
    main()
