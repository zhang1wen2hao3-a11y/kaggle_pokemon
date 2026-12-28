# by_deck 重组记录（2026-12-28）

## 最终结构

- `D:/ptcg_replays/by_deck` 下共有 **18** 个文件夹、**6,372** 个 `*-replay.json`。
- 其中 15 个来自第二张图的 meta 名称；另外按你的要求新增 `Shuppet+Dhelmise`、`Beldum+Metang`，剩余少量归入 `Other`。
- Windows 文件名不能含 `/`，所以 meta 名称里的 `Lopunny/Froslass` 这类写法落到目录时用 `+` 代替。

| 文件夹 | episode 数 |
|---|---:|
| `TealOgerpon` | 1,575 |
| `Slowking` | 1,043 |
| `Blaziken` | 773 |
| `Dragapult` | 648 |
| `Shuppet+Dhelmise` | 488 |
| `Beldum+Metang` | 473 |
| `Lopunny+Froslass` | 354 |
| `Ogerpon+Hydrapple` | 293 |
| `MegaLucario` | 255 |
| `Alakazam` | 210 |
| `Lopunny+Dudunsparce` | 181 |
| `Other` | 70 |
| `Kang+Crustle` | 7 |
| `Zoroark` | 2 |
| `Grimmsnarl` | 0 |
| `Kang+Cornerstone` | 0 |
| `Kang+RagingBolt` | 0 |
| `Lopunny+Clefairy` | 0 |

空文件夹（目标 meta 里存在，但最终 ≥1050 的选中 episode 中为 0）：`Grimmsnarl`, `Kang+Cornerstone`, `Kang+RagingBolt`, `Lopunny+Clefairy`。

## 移动与删除

- 选中的 6,372 个 episode 全部移动/归入上述 18 类。
- 来源：D 盘 3,805、archive tar 2,287、项目目录 280。
- 对 D 盘和项目目录：移动后删除原路径；同一 episode 在 D/项目的其它重复副本也删除（共删除 3,366 个重复文件）。
- archive tar 里的原始副本无法在不动 tar 的情况下删除；选中的 2,287 个 archive episode 从 tar 提取后放进了 by_deck，tar 本身保持原样。
- 旧 `by_deck` 中不满足 ≥1050 的文件、旧 282 个子目录和旧 `_index.tsv/_sources.tsv` 已移到 `D:/ptcg_replays/by_deck_lowscore_20261228/`（1,689 个 replay 文件），没有删除。

## 分类口径

- 一个 episode 只放一个类别；取 **最终分数较高** 的那个 ≥1050 视角作为分类依据（同分取 seat 0）。
- 先按第一张图的 10 个主体名映射到第二张图的 15 类；再按主体名+副卡组名细分。
- `Blaziken` 类实际承接的是 Dragapult ex + Blaziken ex 的变体；纯 Dragapult 变体进 `Dragapult`。
- `TealOgerpon` 类包含 Teal Mask Ogerpon toolbox 等；带 Hydrapple ex 的进 `Ogerpon+Hydrapple`。
- `Shuppet+Dhelmise` 和 `Beldum+Metang` 单独成类；其它剩余小类进 `Other`。

## 产物

- `data/replay_inventory/by_deck_manifest.tsv`：最终 episode → 类别 / 新路径。
- `data/replay_inventory/moved_manifest.tsv`：移动记录（旧路径 → 新路径）。
- `data/replay_inventory/reorg_plan.tsv`：分类计划（含 primary seat / score）。
- `data/replay_inventory/deck_lists_selected.jsonl`：用于分类的双方 60 张卡表。

注意：本步骤没有物化帧；移动的是原始回放文件。

