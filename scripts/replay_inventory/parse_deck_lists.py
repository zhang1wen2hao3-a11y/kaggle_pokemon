import json
import multiprocessing as mp
import os
import sys
import time

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
SELECTED = os.path.join(ROOT, "data/replay_inventory/selected_episodes_meta.jsonl")
OUT = os.path.join(ROOT, "data/replay_inventory/deck_lists_selected.jsonl")
ARCHIVE_ROOT = "/tmp/replay_archive_selected"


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


def parse_one(args):
    episode_id, source, path, tar_member = args
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return {
            "episode_id": episode_id,
            "source": source,
            "path": path,
            "tar_member": tar_member,
            "decks": {str(seat): deck for seat, deck in decks_of(data.get("steps") or []).items()},
            "error": None,
        }
    except Exception as exc:
        return {
            "episode_id": episode_id,
            "source": source,
            "path": path,
            "tar_member": tar_member,
            "decks": {},
            "error": repr(exc),
        }


def main():
    jobs = int(os.environ.get("JOBS", "12"))
    tasks = []
    for line in open(SELECTED, encoding="utf-8"):
        rec = json.loads(line)
        if rec["source"] == "D_kaggle_archive":
            path = os.path.join(ARCHIVE_ROOT, rec["tar_member"])
            tar_member = rec["tar_member"]
        else:
            path = rec["path"]
            tar_member = None
        tasks.append((rec["episode_id"], rec["source"], path, tar_member))
    missing = [t for t in tasks if not os.path.exists(t[2])]
    print("tasks", len(tasks), "missing", len(missing), file=sys.stderr)
    t0 = time.time()
    with open(OUT, "w", encoding="utf-8") as fh, mp.Pool(jobs) as pool:
        for i, rec in enumerate(pool.imap_unordered(parse_one, tasks, chunksize=1), 1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(f"{i}/{len(tasks)} {i/(time.time()-t0):.1f}/s", file=sys.stderr, flush=True)
    print("done in", round(time.time() - t0, 1), "s", file=sys.stderr)


if __name__ == "__main__":
    main()
