import os
import sys
import tarfile
from collections import Counter

path = sys.argv[1]
counts = Counter()
total_replay = 0
total_members = 0
with tarfile.open(path, "r|gz") as tf:
    for m in tf:
        total_members += 1
        top = m.name.split("/", 1)[0]
        if m.isfile() and m.name.endswith("-replay.json"):
            counts[top] += 1
            total_replay += 1
        elif m.isdir() and "/" not in m.name.rstrip("/"):
            counts[top] += 0

print("archive", path)
print("members", total_members, "replay_json", total_replay)
for k, v in counts.most_common():
    print(f"{v}\t{k}")
