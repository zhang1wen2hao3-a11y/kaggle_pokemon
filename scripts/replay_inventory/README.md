# 回放盘点与 by_deck 重组脚本（2026-12-28）

一次性管线，路径按本机环境硬编码；最终产物在 `data/replay_inventory/`，报告在
`docs/replay_inventory_2026-12-28.md` 和 `docs/replay_reorg_2026-12-28.md`。

顺序：

1. `scan_metadata.py`：扫描三个来源（目录 + tar），输出 `data/replay_meta_scan.jsonl`；
2. `select_episodes.py`：按最终榜单分数 ≥1050 选 episode，输出 `selected_episodes_meta.jsonl`、
   `public_episodes_meta.jsonl`、`archive_selected_members.txt`；
3. 从 archive tar 解压选中的 member 到 `/tmp/replay_archive_selected`；
4. `parse_selected.py`：解析选中 episode 的 decisions / deck hash，输出 `parsed_selected.jsonl`；
5. `report.py` + `finalize.py`：生成 `summary.json`、`missing_ratings.tsv`、可读 TSV 和盘点报告；
6. `parse_deck_lists.py`：解析选中 episode 双方 60 张卡表，输出 `deck_lists_selected.jsonl`；
7. `classify_archetypes.py`：按 target meta 分组，输出 `reorg_plan.tsv`；
8. `move_by_deck.py --execute`：移动高分 episode 到 `D:/ptcg_replays/by_deck/<类别>/`，
   删除原路径和本地重复副本，旧的非高分 by_deck 移到 `by_deck_lowscore_20261228/`；
9. `finalize_reorg.py`：生成 `by_deck_manifest.tsv` 和重组报告。

评分表使用：

`data/leaderboard/the-pokemon-company-ptcg-ai-battle-challenge-playground-publicleaderboard-2026-12-27T02:01:41.csv`

旧的 `data/lb_scores.json`（2026-11-08 快照，657 队）不是本次主口径。

注：`move_by_deck.py` 是破坏性步骤（会删除原路径/重复文件），运行前先用无 `--execute` 的 dry-run。
