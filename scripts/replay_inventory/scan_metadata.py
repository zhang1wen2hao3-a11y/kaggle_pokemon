import csv
import json
import os
import re
import sys
import tarfile
import time
import unicodedata
from collections import Counter, defaultdict

SOURCES = [
    ("D_ptcg_replays", "/mnt/d/ptcg_replays", "dir"),
    ("D_kaggle_archive", "/mnt/d/kaggle/kaggle-archive/epsoide_archive_20261213.tar.gz", "tar"),
    ("project", "/home/zhang/code/kaggle/the-pokemon-company", "dir"),
]

RATING_CSV = "/home/zhang/code/kaggle/the-pokemon-company/data/leaderboard/the-pokemon-company-ptcg-ai-battle-challenge-playground-publicleaderboard-2026-12-27T02:01:41.csv"
OUT = "/home/zhang/code/kaggle/kaggle_pokemon/data/replay_meta_scan.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def norm(s):
    return unicodedata.normalize("NFKC", str(s or "")).strip().casefold()

# ratings
rows = list(csv.DictReader(open(RATING_CSV, encoding="utf-8-sig")))
exact = {}
normed = {}
for r in rows:
    name = (r.get("TeamName") or "").strip()
    try:
        score = float(r.get("Score") or 0)
    except ValueError:
        score = 0.0
    if name:
        exact[name] = score
        normed[norm(name)] = score
print("teams", len(rows), "unique names", len(exact), "threshold", 1050, file=sys.stderr)

def parse_info(prefix_bytes):
    text = prefix_bytes.decode("utf-8", errors="ignore")
    m = re.search(r'"info"\s*:\s*(\{)', text)
    if not m:
        return None
    try:
        info, _ = json.JSONDecoder().raw_decode(text[m.start(1):])
        return info
    except Exception:
        return None

def names_from_info(info):
    if not isinstance(info, dict):
        return [], []
    agents = info.get("Agents") or []
    agent_names = [a.get("Name") if isinstance(a, dict) else None for a in agents]
    teams = info.get("TeamNames") or []
    if not teams:
        teams = agent_names
    return [t for t in teams if t], agent_names

def scan_dir(label, root):
    n = 0
    for base, dirs, files in os.walk(root):
        for f in files:
            if not f.endswith("-replay.json"):
                continue
            n += 1
            path = os.path.join(base, f)
            rel = os.path.relpath(path, root)
            sub = rel.split(os.sep)[0] if os.sep in rel else "."
            try:
                with open(path, "rb") as fh:
                    prefix = fh.read(256 * 1024)
            except OSError as e:
                prefix = b""
            info = parse_info(prefix)
            names, agents = names_from_info(info)
            yield {
                "source": label,
                "subdir": sub,
                "episode": f,
                "path": path,
                "team0": names[0] if len(names) > 0 else None,
                "team1": names[1] if len(names) > 1 else None,
                "agents": agents,
                "info_parsed": info is not None,
            }
            if n % 1000 == 0:
                print(f"{label}: {n} files", file=sys.stderr, flush=True)
    print(f"{label}: total {n}", file=sys.stderr, flush=True)

def scan_tar(label, path):
    n = 0
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith("-replay.json"):
                continue
            n += 1
            f = tf.extractfile(m)
            prefix = f.read(256 * 1024) if f else b""
            info = parse_info(prefix)
            names, agents = names_from_info(info)
            yield {
                "source": label,
                "subdir": m.name.split("/", 1)[0],
                "episode": os.path.basename(m.name),
                "tar_member": m.name,
                "team0": names[0] if len(names) > 0 else None,
                "team1": names[1] if len(names) > 1 else None,
                "agents": agents,
                "info_parsed": info is not None,
            }
            if n % 1000 == 0:
                print(f"{label}: {n} files", file=sys.stderr, flush=True)
    print(f"{label}: total {n}", file=sys.stderr, flush=True)

def main():
    t0 = time.time()
    with open(OUT, "w", encoding="utf-8") as out:
        for label, path, kind in SOURCES:
            it = scan_tar(label, path) if kind == "tar" else scan_dir(label, path)
            for rec in it:
                for i, name in enumerate((rec.get("team0"), rec.get("team1"))):
                    score = exact.get(name) if name else None
                    if score is None and name:
                        score = normed.get(norm(name))
                    rec[f"score{i}"] = score
                rec["episode_id"] = int(re.search(r"(\d+)", rec["episode"]).group(1)) if re.search(r"(\d+)", rec["episode"]) else None
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("written", OUT, "in", round(time.time()-t0, 1), "s", file=sys.stderr)

if __name__ == "__main__":
    main()
