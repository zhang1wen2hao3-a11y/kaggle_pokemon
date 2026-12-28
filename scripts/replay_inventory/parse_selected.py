import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
SELECTED = os.path.join(ROOT, "data/replay_inventory/selected_episodes_meta.jsonl")
OUT = os.path.join(ROOT, "data/replay_inventory/parsed_selected.jsonl")
ARCHIVE_ROOT = "/tmp/replay_archive_selected"


def deck_hash(deck):
    return hashlib.sha1(
        ",".join(str(x) for x in sorted(deck)).encode()
    ).hexdigest()[:12]


def decks_of(steps):
    out = {}

    def is_deck(act):
        return (
            isinstance(act, list)
            and len(act) == 60
            and all(isinstance(x, int) for x in act)
        )

    n = len(steps or [])
    for t in range(n):
        for j, ent in enumerate(steps[t] or []):
            if not ent:
                continue
            if j not in out and is_deck(ent.get("action")):
                out[j] = list(ent["action"])
            if j in out or t + 1 >= n:
                continue
            if j >= len(steps[t + 1] or []):
                continue
            sel = (ent.get("observation") or {}).get("select")
            if sel is not None:
                continue
            nxt = (steps[t + 1][j] or {}).get("action")
            if is_deck(nxt):
                out[j] = list(nxt)
        if len(out) >= 2:
            break
    return out


def decision_counts(steps):
    n = len(steps or [])
    counts = [0, 0]
    for t in range(1, n):
        cur, prev = steps[t] or [], steps[t - 1] or []
        for j, ent in enumerate(cur):
            if not ent or j >= len(prev):
                continue
            if not ent.get("action"):
                continue
            obs = (prev[j] or {}).get("observation") or {}
            if obs.get("select") is None:
                continue
            if j >= len(counts):
                counts.extend([0] * (j + 1 - len(counts)))
            counts[j] += 1
    return counts


def parse_one(args):
    episode_id, source, path, tar_member = args
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        steps = data.get("steps") or []
        counts = decision_counts(steps)
        decks = {
            str(seat): deck_hash(deck) for seat, deck in decks_of(steps).items()
        }
        return {
            "episode_id": episode_id,
            "source": source,
            "path": path,
            "tar_member": tar_member,
            "n_steps": len(steps),
            "decisions": counts,
            "decks": decks,
            "error": None,
        }
    except Exception as exc:
        return {
            "episode_id": episode_id,
            "source": source,
            "path": path,
            "tar_member": tar_member,
            "error": repr(exc),
        }


def main():
    jobs = int(os.environ.get("JOBS", "12"))
    tasks = []
    for line in open(SELECTED, encoding="utf-8"):
        rec = json.loads(line)
        source = rec["source"]
        if source == "D_kaggle_archive":
            path = os.path.join(ARCHIVE_ROOT, rec["tar_member"])
            tar_member = rec["tar_member"]
        else:
            path = rec["path"]
            tar_member = None
        tasks.append((rec["episode_id"], source, path, tar_member))
    missing = [t for t in tasks if not os.path.exists(t[2])]
    print("tasks", len(tasks), "missing", len(missing), file=sys.stderr)
    if missing:
        print("missing examples", missing[:5], file=sys.stderr)

    t0 = time.time()
    written = 0
    with open(OUT, "w", encoding="utf-8") as fh, mp.Pool(jobs) as pool:
        for i, rec in enumerate(pool.imap_unordered(parse_one, tasks, chunksize=1), 1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            if i % 200 == 0:
                print(f"{i}/{len(tasks)} {i/(time.time()-t0):.1f}/s", file=sys.stderr, flush=True)
    print("done", written, "in", round(time.time() - t0, 1), "s ->", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
