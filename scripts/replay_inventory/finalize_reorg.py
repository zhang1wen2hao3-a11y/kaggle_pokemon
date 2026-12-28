import csv
import json
import os
from collections import Counter

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
PLAN = os.path.join(ROOT, "data/replay_inventory/reorg_plan.tsv")
MOVES = os.path.join(ROOT, "data/replay_inventory/moved_manifest.tsv")
OUT_TSV = os.path.join(ROOT, "data/replay_inventory/by_deck_manifest.tsv")
OUT_MD = os.path.join(ROOT, "docs/replay_reorg_2026-12-28.md")
BY_DECK = "/mnt/d/ptcg_replays/by_deck"
BACKUP = "/mnt/d/ptcg_replays/by_deck_lowscore_20261228"

plan = {r["episode_id"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"), delimiter="\t")}
moves = list(csv.DictReader(open(MOVES, encoding="utf-8"), delimiter="\t"))

with open(OUT_TSV, "w", encoding="utf-8") as fh:
    fh.write("episode_id\tcategory\tprimary_seat\tprimary_team\tprimary_score\tsource\tnew_path\n")
    for m in sorted(moves, key=lambda r: (r["category"], int(r["episode_id"]))):
        p = plan[m["episode_id"]]
        fh.write(
            "\t".join(
                [
                    m["episode_id"],
                    m["category"],
                    p["primary_seat"],
                    p["primary_team"],
                    p["primary_score"],
                    m["source"],
                    m["new_path"],
                ]
            )
            + "\n"
        )

counts = {}
for name in sorted(os.listdir(BY_DECK)):
    path = os.path.join(BY_DECK, name)
    if os.path.isdir(path):
        counts[name] = sum(
            1 for f in os.listdir(path) if f.endswith("-replay.json")
        )
backup_files = sum(
    1 for _, _, files in os.walk(BACKUP) for f in files if f.endswith("-replay.json")
)
source_counts = Counter(m["source"] for m in moves)

lines = []
lines.append("# by_deck 重组记录（2026-12-28）")
lines.append("")
lines.append("## 最终结构")
lines.append("")
lines.append(f"- `D:/ptcg_replays/by_deck` 下共有 **{len(counts)}** 个文件夹、**{sum(counts.values()):,}** 个 `*-replay.json`。")
lines.append("- 其中 15 个来自第二张图的 meta 名称；另外按你的要求新增 `Shuppet+Dhelmise`、`Beldum+Metang`，剩余少量归入 `Other`。")
lines.append("- Windows 文件名不能含 `/`，所以 meta 名称里的 `Lopunny/Froslass` 这类写法落到目录时用 `+` 代替。")
lines.append("")
lines.append("| 文件夹 | episode 数 |")
lines.append("|---|---:|")
for name, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
    lines.append(f"| `{name}` | {n:,} |")
lines.append("")
empty = [name for name, n in counts.items() if n == 0]
lines.append(f"空文件夹（目标 meta 里存在，但最终 ≥1050 的选中 episode 中为 0）：{', '.join(f'`{x}`' for x in empty) or '无'}。")
lines.append("")
lines.append("## 移动与删除")
lines.append("")
lines.append(f"- 选中的 6,372 个 episode 全部移动/归入上述 18 类。")
lines.append(f"- 来源：D 盘 {source_counts['D_ptcg_replays']:,}、archive tar {source_counts['D_kaggle_archive']:,}、项目目录 {source_counts['project']:,}。")
lines.append("- 对 D 盘和项目目录：移动后删除原路径；同一 episode 在 D/项目的其它重复副本也删除（共删除 3,366 个重复文件）。")
lines.append("- archive tar 里的原始副本无法在不动 tar 的情况下删除；选中的 2,287 个 archive episode 从 tar 提取后放进了 by_deck，tar 本身保持原样。")
lines.append(f"- 旧 `by_deck` 中不满足 ≥1050 的文件、旧 282 个子目录和旧 `_index.tsv/_sources.tsv` 已移到 `D:/ptcg_replays/by_deck_lowscore_20261228/`（{backup_files:,} 个 replay 文件），没有删除。")
lines.append("")
lines.append("## 分类口径")
lines.append("")
lines.append("- 一个 episode 只放一个类别；取 **最终分数较高** 的那个 ≥1050 视角作为分类依据（同分取 seat 0）。")
lines.append("- 先按第一张图的 10 个主体名映射到第二张图的 15 类；再按主体名+副卡组名细分。")
lines.append("- `Blaziken` 类实际承接的是 Dragapult ex + Blaziken ex 的变体；纯 Dragapult 变体进 `Dragapult`。")
lines.append("- `TealOgerpon` 类包含 Teal Mask Ogerpon toolbox 等；带 Hydrapple ex 的进 `Ogerpon+Hydrapple`。")
lines.append("- `Shuppet+Dhelmise` 和 `Beldum+Metang` 单独成类；其它剩余小类进 `Other`。")
lines.append("")
lines.append("## 产物")
lines.append("")
lines.append("- `data/replay_inventory/by_deck_manifest.tsv`：最终 episode → 类别 / 新路径。")
lines.append("- `data/replay_inventory/moved_manifest.tsv`：移动记录（旧路径 → 新路径）。")
lines.append("- `data/replay_inventory/reorg_plan.tsv`：分类计划（含 primary seat / score）。")
lines.append("- `data/replay_inventory/deck_lists_selected.jsonl`：用于分类的双方 60 张卡表。")
lines.append("")
lines.append("注意：本步骤没有物化帧；移动的是原始回放文件。")
lines.append("")

with open(OUT_MD, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

print("wrote", OUT_TSV, OUT_MD)
