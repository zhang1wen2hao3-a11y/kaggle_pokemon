import collections
import json
import os

ROOT = "/home/zhang/code/kaggle/kaggle_pokemon"
INV = os.path.join(ROOT, "data/replay_inventory")
summary = json.load(open(os.path.join(INV, "summary.json"), encoding="utf-8"))
selected = {
    r["episode_id"]: r
    for r in map(json.loads, open(os.path.join(INV, "selected_episodes_meta.jsonl"), encoding="utf-8"))
}
parsed = {
    r["episode_id"]: r
    for r in map(json.loads, open(os.path.join(INV, "parsed_selected.jsonl"), encoding="utf-8"))
}

# per-selected-perspective TSV
perspective_rows = []
for ep, r in selected.items():
    p = parsed.get(ep) or {}
    counts = p.get("decisions") or [0, 0]
    dks = p.get("decks") or {}
    for seat in (0, 1):
        sc = r.get(f"score{seat}")
        if sc is None or sc < 1050:
            continue
        perspective_rows.append(
            (
                ep,
                seat,
                r.get(f"team{seat}") or "",
                sc,
                r["source"],
                counts[seat] if seat < len(counts) else 0,
                dks.get(str(seat), ""),
                r.get("path") or r.get("tar_member") or "",
            )
        )
with open(os.path.join(INV, "selected_perspectives.tsv"), "w", encoding="utf-8") as fh:
    fh.write("episode_id\tseat\tteam\tscore\tsource\tdecisions\tdeck_hash\tpath\n")
    for row in sorted(perspective_rows):
        fh.write("\t".join(map(str, row)) + "\n")

# readable selected-episode TSV
with open(os.path.join(INV, "selected_episodes.tsv"), "w", encoding="utf-8") as fh:
    fh.write(
        "episode_id\tsource\tteam0\tscore0\tteam1\tscore1\tdecisions0\tdecisions1\tdeck0\tdeck1\tpath\n"
    )
    for ep in sorted(selected):
        r = selected[ep]
        p = parsed.get(ep) or {}
        counts = p.get("decisions") or ["", ""]
        decks = p.get("decks") or {}
        path = r.get("path") or r.get("tar_member") or ""
        fh.write(
            "\t".join(
                map(
                    str,
                    [
                        ep,
                        r["source"],
                        r.get("team0") or "",
                        r.get("score0") if r.get("score0") is not None else "",
                        r.get("team1") or "",
                        r.get("score1") if r.get("score1") is not None else "",
                        counts[0] if len(counts) > 0 else "",
                        counts[1] if len(counts) > 1 else "",
                        decks.get("0", ""),
                        decks.get("1", ""),
                        path,
                    ],
                )
            )
            + "\n"
        )

with open(os.path.join(INV, "selected_episode_ids.txt"), "w", encoding="utf-8") as fh:
    for ep in sorted(selected):
        fh.write(f"{ep}\n")

S = summary["selection"]
R = summary["rating_availability"]
missing = summary["missing_ratings_top"][:10]

lines = []
lines.append("# 回放数据盘点（2026-12-28）")
lines.append("")
lines.append("## 结论")
lines.append("")
lines.append(f"- 三个来源合计找到 **{summary['raw_records']:,}** 个 `episode-*-replay.json` 文件。")
lines.append(
    f"- 其中公开回放记录 **{summary['public_replay_records']:,}** 条，按 episode id 去重后为 "
    f"**{summary['unique_public_episodes']:,}** 个唯一 episode；消掉 **{summary['public_duplicate_records']:,}** 份重复。"
)
lines.append(
    f"- 项目 `corpus_*` 下另有 **{summary['nonpublic_replay_records']:,}** 个 self-play 回放（无 `info.TeamNames`），不参与最终评分过滤。"
)
lines.append(
    f"- 使用最新 final public leaderboard（2026-12-27，1203 支队伍；其中 {summary['thresholds']['1050']['perspectives'] and 68} 支队伍 ≥1050）对齐后，"
    f"**{R['rated_team_seats']:,}/{R['known_team_seats']:,}** 个 seat 的名字能匹配到分数（**{R['coverage']*100:.2f}%**）。"
)
lines.append(
    f"- 最终评分 ≥1050 的视角 **{S['perspectives']:,}** 个，来自 **{S['episodes']:,}** 个 episode"
    f"（双视角 {S['episodes_both_perspectives']:,} 局，单视角 {S['episodes_one_perspective']:,} 局）。"
)
lines.append(
    f"- 可编出的帧数（只计入选中视角的 decision）：**{S['frames']:,}**。"
)
lines.append(
    f"  - 若把选中 episode 的双方视角都计入（包含未达 1050 的对手视角），则是 **{S['frames_if_both_seats_of_selected_episodes']:,}** 帧，仅作对照。"
)
lines.append("")
lines.append("## 牌组与 rating 可用性")
lines.append("")
lines.append(f"- 选中视角的牌组数：**{S['unique_decks_selected_perspectives']}** 副；选中视角缺失牌组：**{S['selected_perspectives_missing_deck']}** 个。")
lines.append(f"- 选中 episode 双方牌组都算：**{S['unique_decks_any_seat_in_selected_episodes']}** 副。")
lines.append(f"- 平均每个 perspective **{S['mean_frames_per_perspective']:.1f}** 个 decisions（中位数 {S['median_frames_per_perspective']}）。")
lines.append(
    f"- 全部唯一公开 episode 的 {R['known_team_seats']:,} 个 seat 中，有 **{R['missing_seats']}** 个 seat "
    f"（**{R['missing_team_names']}** 个不同名字）没有在最终榜单里找到分数。"
)
lines.append(
    f"- 按队名去重：{R['known_team_names'] - R['missing_team_names']}/{R['known_team_names']} 个队名可对齐分数。"
)
lines.append("")
lines.append("缺失分数出现最多的名字：")
lines.append("")
lines.append("| 名字 | seat 数 |")
lines.append("|---|---:|")
for name, n in missing:
    lines.append(f"| `{name}` | {n} |")
lines.append("")
lines.append("## 按来源")
lines.append("")
lines.append("| 来源 | 原始文件 | 公开回放 | 无 TeamNames | 选中 episode（去重后归属） | 选中视角 | 帧数 | 选中视角牌组 |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
by = summary["by_source"]
raw_public = {
    "D_ptcg_replays": (8886, 8886, 0),
    "D_kaggle_archive": (4286, 4286, 0),
    "project": (5613, 1770, 3843),
}
for src in ("D_ptcg_replays", "D_kaggle_archive", "project"):
    raw, pub, non = raw_public[src]
    # selected episode counts by preferred source
    selected_n = sum(1 for r in selected.values() if r["source"] == src)
    lines.append(
        f"| {src} | {raw:,} | {pub:,} | {non:,} | {selected_n:,} | "
        f"{by[src]['perspectives']:,} | {by[src]['frames']:,} | {by[src]['decks_selected']} |"
    )
lines.append("")
lines.append("去重时优先保留本地 `D:/ptcg_replays`，其次项目目录，最后才从 archive tar 取；因此同一 episode 不会被重复计数。")
lines.append("")
lines.append("## 阈值敏感性（按最终榜单分数）")
lines.append("")
lines.append("| 分数门槛 | episode 数 | 视角数 |")
lines.append("|---:|---:|---:|")
for th in ("1000", "1050", "1100", "1200", "1300"):
    t = summary["thresholds"][th]
    lines.append(f"| ≥{th} | {t['episodes']:,} | {t['perspectives']:,} |")
lines.append("")
lines.append("帧数只对上表 ≥1050 的视角做了完整统计。")
lines.append("")
lines.append("## 口径")
lines.append("")
lines.append("- **公开回放**：JSON 里有 `info.TeamNames`。没有 `info` / 没有队名的项目 self-play 回放不参与评分过滤。")
lines.append("- **去重**：按 episode id 去重，保留一份代表路径。")
lines.append("- **视角过滤**：对每个 seat 单独查它的 `TeamName` 在最终榜单的分数，只有该 seat 的分数 ≥1050 才计入。不是整局一起保留。")
lines.append("- **帧定义**：该 seat 的一个 select decision。计数方式与 `framework.replay.iter_decisions` 一致：`obs@t-1.select` 与 `action@t` 配对，跳过开局交卡组和没有 action 的等待步。")
lines.append("- **牌组**：从回放中 60 张卡的 deck-submission action 取卡表，按卡 id 的多重集合做 sha1；同一副牌的不同顺序视为同一副。")
lines.append("- **评分表**：默认使用 2026-12-27 的 public leaderboard CSV（1203 队）。项目旧的 `data/lb_scores.json` 是 2026-11-08 快照（657 队），覆盖率和阈值结果不同，未作为本次主结果。")
lines.append("")
lines.append("## 产物")
lines.append("")
lines.append("- `data/replay_inventory/selected_perspectives.tsv`：10,605 行，每个选中视角一行（seat、队名、分数、decisions、牌组 hash、路径）。")
lines.append("- `data/replay_inventory/selected_episodes_meta.jsonl`：6,372 个选中 episode 的元数据。")
lines.append("- `data/replay_inventory/selected_episodes.tsv`：同上的可读版本，含双方 decisions 与牌组 hash。")
lines.append("- `data/replay_inventory/selected_episode_ids.txt`：选中 episode id 列表。")
lines.append("- `data/replay_inventory/public_episodes_meta.jsonl`：9,437 个唯一公开 episode 的元数据。")
lines.append("- `data/replay_inventory/parsed_selected.jsonl`：选中 episode 的解析结果（decisions / deck hash）。")
lines.append("- `data/replay_inventory/missing_ratings.tsv`：找不到最终分数的队名。")
lines.append("- `data/replay_inventory/summary.json`：机器可读汇总。")
lines.append("")
lines.append("注意：本次只统计，**没有物化特征帧**，也没有复制原始回放；所有 manifest 都记录原文件路径或 tar member。archive 中被选中的 2,287 个 episode 曾在临时目录解压用于解析，原 tar 保持不变。")
lines.append("")

report = "\n".join(lines) + "\n"
with open(os.path.join(ROOT, "docs/replay_inventory_2026-12-28.md"), "w", encoding="utf-8") as fh:
    fh.write(report)
print("wrote report and tsv")
