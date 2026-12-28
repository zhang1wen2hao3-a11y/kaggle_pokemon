> 注：本盘点完成后，6,372 个高分 episode 已按 archetype 移入 `D:/ptcg_replays/by_deck`；最终路径见 `data/replay_inventory/by_deck_manifest.tsv` 和 `docs/replay_reorg_2026-12-28.md`。本报告里的原始路径是盘点时快照。

# 回放数据盘点（2026-12-28）

## 结论

- 三个来源合计找到 **18,785** 个 `episode-*-replay.json` 文件。
- 其中公开回放记录 **14,942** 条，按 episode id 去重后为 **9,437** 个唯一 episode；消掉 **5,505** 份重复。
- 项目 `corpus_*` 下另有 **3,843** 个 self-play 回放（无 `info.TeamNames`），不参与最终评分过滤。
- 使用最新 final public leaderboard（2026-12-27，1203 支队伍；其中 68 支队伍 ≥1050）对齐后，**18,558/18,874** 个 seat 的名字能匹配到分数（**98.33%**）。
- 最终评分 ≥1050 的视角 **10,605** 个，来自 **6,372** 个 episode（双视角 4,233 局，单视角 2,139 局）。
- 可编出的帧数（只计入选中视角的 decision）：**2,174,951**。
  - 若把选中 episode 的双方视角都计入（包含未达 1050 的对手视角），则是 **2,543,025** 帧，仅作对照。

## 牌组与 rating 可用性

- 选中视角的牌组数：**103** 副；选中视角缺失牌组：**0** 个。
- 选中 episode 双方牌组都算：**354** 副。
- 平均每个 perspective **205.1** 个 decisions（中位数 196）。
- 全部唯一公开 episode 的 18,874 个 seat 中，有 **316** 个 seat （**32** 个不同名字）没有在最终榜单里找到分数。
- 按队名去重：860/892 个队名可对齐分数。

缺失分数出现最多的名字：

| 名字 | seat 数 |
|---|---:|
| `s0bf5_3eaa_lr2e4` | 65 |
| `Prashant Rawat` | 41 |
| `cand0904R1` | 36 |
| `ph3_2617_v2` | 29 |
| `cand0bf5S` | 24 |
| `Octavi Grau` | 16 |
| `tai` | 16 |
| `Jemin Morabiya` | 12 |
| `Prime Directive` | 11 |
| `Zhang WenHao1` | 10 |

## 按来源

| 来源 | 原始文件 | 公开回放 | 无 TeamNames | 选中 episode（去重后归属） | 选中视角 | 帧数 | 选中视角牌组 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D_ptcg_replays | 8,886 | 8,886 | 0 | 3,805 | 6,502 | 1,343,619 | 80 |
| D_kaggle_archive | 4,286 | 4,286 | 0 | 2,287 | 3,685 | 747,717 | 51 |
| project | 5,613 | 1,770 | 3,843 | 280 | 418 | 83,615 | 50 |

去重时优先保留本地 `D:/ptcg_replays`，其次项目目录，最后才从 archive tar 取；因此同一 episode 不会被重复计数。

## 阈值敏感性（按最终榜单分数）

| 分数门槛 | episode 数 | 视角数 |
|---:|---:|---:|
| ≥1000 | 8,404 | 13,570 |
| ≥1050 | 6,372 | 10,605 |
| ≥1100 | 5,899 | 9,543 |
| ≥1200 | 4,758 | 6,827 |
| ≥1300 | 4,268 | 5,157 |

帧数只对上表 ≥1050 的视角做了完整统计。

## 口径

- **公开回放**：JSON 里有 `info.TeamNames`。没有 `info` / 没有队名的项目 self-play 回放不参与评分过滤。
- **去重**：按 episode id 去重，保留一份代表路径。
- **视角过滤**：对每个 seat 单独查它的 `TeamName` 在最终榜单的分数，只有该 seat 的分数 ≥1050 才计入。不是整局一起保留。
- **帧定义**：该 seat 的一个 select decision。计数方式与 `framework.replay.iter_decisions` 一致：`obs@t-1.select` 与 `action@t` 配对，跳过开局交卡组和没有 action 的等待步。
- **牌组**：从回放中 60 张卡的 deck-submission action 取卡表，按卡 id 的多重集合做 sha1；同一副牌的不同顺序视为同一副。
- **评分表**：默认使用 2026-12-27 的 public leaderboard CSV（1203 队）。项目旧的 `data/lb_scores.json` 是 2026-11-08 快照（657 队），覆盖率和阈值结果不同，未作为本次主结果。

## 产物

- `data/replay_inventory/selected_perspectives.tsv`：10,605 行，每个选中视角一行（seat、队名、分数、decisions、牌组 hash、路径）。
- `data/replay_inventory/selected_episodes_meta.jsonl`：6,372 个选中 episode 的元数据。
- `data/replay_inventory/selected_episodes.tsv`：同上的可读版本，含双方 decisions 与牌组 hash。
- `data/replay_inventory/selected_episode_ids.txt`：选中 episode id 列表。
- `data/replay_inventory/public_episodes_meta.jsonl`：9,437 个唯一公开 episode 的元数据。
- `data/replay_inventory/parsed_selected.jsonl`：选中 episode 的解析结果（decisions / deck hash）。
- `data/replay_inventory/missing_ratings.tsv`：找不到最终分数的队名。
- `data/replay_inventory/summary.json`：机器可读汇总。

注意：本次只统计，**没有物化特征帧**，也没有复制原始回放；所有 manifest 都记录原文件路径或 tar member。archive 中被选中的 2,287 个 episode 曾在临时目录解压用于解析，原 tar 保持不变。

