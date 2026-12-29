# BC 输入物化（小切片，2026-12-28）

## 范围

- 从当前 `D:/ptcg_replays/by_deck` 的 14 个非空类别各取 1 个 episode，共 14 个 replay。
- 只保留最终 leaderboard 分数 ≥1050 的视角；若双方都 ≥1050，则双方视角都物化。
- 产物：`data/bc_materialize/slice_v0/`，共 14 个 episode NPZ、`frames.jsonl`、`manifest.json`，约 35 MB。
- 小切片共 **4,014 帧**（含额外识别出的 51 个零 pick 决策帧）。

## 重要发现：replay 是 BO3，不是单局

一个 `*-replay.json` 里可以有最多 3 个 round，`observation.current.round` 会从 1 变成 2、3。直接按整份 replay 取标签会把不同 round 的牌库/奖赏/手牌混在一起。

处理方式：

- 按 `current.round` 切分；每个 round 单独作为一局物化。
- 下一 round 开始时 `players[*].win` 的增量给出上一 round 的胜者。
- 最后一 round 的胜者用顶层 match `rewards`（BO3 的最后一场/2-0 收尾都是 match 胜者）。
- 因此每帧的 `value` 是 **round 级 ±1**；另保存顶层 match 级 ±1 作为 `match_value`。
- 样本 `episode-123382765`：round 1/2/3 胜者为 0/1/0。

## 输入张量

每个 token 的 `content[320]` 固定分槽：

```text
[CardVec 64][SourceVec 64][EffectVec 64][dynamic 128]
```

- `CardVec`：卡牌节点缓存；
- `SourceVec`：attack / ability 节点；
- `EffectVec`：卡牌级效果聚合；attack 选项自身不单独引用首次 effect 节点；
- dynamic：回合/计数/区域/HP/状态/选项字段等 128 维；ROOT 还编码 `I_AM_FIRST`、`FIRST_DECIDED`、`ACTOR_SEAT`、`PARITY`、`last_attack`、supporter、action history、牌库顶/奖赏/未见池摘要。
- 宝可梦实体还编码 12 种能量计数、top-4 招式 [affordable, damage, cost deficit]、weakness/resistance、retreat affordability、HP fraction。
- 状态/上下文 token 上限 192（含 ROOT 与 HISTORY tokens）；合法选项 token 上限 64；最后 1 个 STOP。
- `PublicHistoryTracker` 的 `summary()` 被编码为 `HISTORY_SUMMARY` / `HISTORY_CARD` / `HISTORY_GROUP` / `HISTORY_EVENT` 四类非 option state token；history caps 为 known cards 16、groups 8、candidates/group 4、events 8。
- `option_mask` 只覆盖合法选项和 STOP。
- 关系边实现了 `attachment`、`pre_evolution`、`option_target`、`history_member`；边类型使用 `catpv.config.DEFAULT_RELATION_TYPES`。
- history token 只由当前 seat 的公开 `obs.current` / `obs.select` / `obs.logs` 顺序生成；`visualize` 只用于标签。
- `option_target` 通过 handle/别名覆盖 active、bench、hand、stadium、discard、deck、looking、prize 槽位；奖赏槽位用 card id 0 的 ENTITY token 表示。
- ENERGY/TOOL_CARD/ENERGY_CARD option 的 CardVec 取被附着的具体能量/工具卡，而不是宿主宝可梦。

`TokenBatch` 已实际喂进 `CatPVModel` 验证：logits `[1,1,L]`，value `[1]`，5 个预测头形状正确；当前 slice_v0 实测 max_len=122。

## 标签

策略/价值：

- `action_positions [F,64]`：每个 pick 对应的 OPTION token 位置；`-1` 为 padding。
- `action_length`、`stop_index`、`min_count`、`max_count`。
- STOP 在静态 `option_mask` 中始终是候选；`ActionPolicy` 会根据 prefix 已有 pick 数和 `min_count` / `max_count` 动态屏蔽 STOP/超额 option，避免非法动作。
- `value`（round 级 ±1）+ `value_mask`；`match_value` + mask。

预测头：

| 字段 | 含义 | 小切片 mask 覆盖 |
|---|---|---:|
| `opp_hand_counts` / `opp_hand_mask` | 对手手牌逐卡计数；未知卡用 card id 0（UNK） | 832 / 4,014（20.7%） |
| `opp_prize_counts` / `opp_prize_mask` | 对手当前奖赏卡逐卡计数 | 67 / 4,014（1.7%） |
| `opp_deck_counts` / `opp_deck_mask` | 对手剩余牌库逐卡计数 | 42 / 4,014（1.0%） |
| `opp_next_action_type` / mask | 对手下一决策首个选项类型 | 3,710 / 4,014（92.4%） |
| `threat` / mask | 下一回合实际 KO 代理 | 3,391 / 4,014（84.5%） |

定义：

- `opp_hand`：用旧的 double-view 公共盘面签名找对手视角，再按当前公开 `handCount` 对齐；不足时补 UNK(0)，超出时确定性删卡。它是“已知牌 + UNK”，不是完整真值。公共盘面一致但 observation 时间不同的情况仍存在，因此 `opp_hand_mask` 只表示“拿到了可对齐快照”，不表示全状态严格同刻。
- `opp_prize_counts` / `opp_deck_counts`：从各自视角的奖赏移动日志重建。只有能确定初始 6 张奖赏卡时才生成当前奖赏标签；当前奖赏为空（0 张）时标签就是空集，即使初始 6 张未能重建也直接生成。很多 round 以牌库耗尽/时间结束，对手未翻完 6 张奖赏，于是 mask。`opp_deck_counts` 仅在奖赏和对手手牌都可确定时生成。
- `opp_next_action_type`：当前决策之后，对手下一个决策的首个选项类型（OptionType 0..16）。
- `threat`：下一回合实际 KO 代理：如果对手下一决策开始时的我方 active（serial）在我方下一次同 seat 决策的弃牌堆中，标签为 1，否则 0；找不到对应决策则 mask。

## 零 pick 决策

`bcdataset.replay` 原先沿用 framework 约定，只把非空 `action` 当决策，空 action 视为等待。本版额外识别 `minCount=0`、且在被消费前没有非空 action 的零 pick 决策，共 51 个选中视角帧；它们 `action_length=0`，训练目标是直接 STOP。

## 本切片标签覆盖的结论

- `opp_next_action_type` 和 `threat` 覆盖率高（92.4% / 84.5%），足以先做这两个预测头。
- `opp_hand` 只能做 best-effort；大量帧的“当前手牌”与对手自身观测不在同一时刻，不能假装是精确 oracle。UNK 类和 mask 都保留，训练时可以选 `mask` 还是把 UNK 当一类。
- `opp_prize` / `opp_deck` 在这批公开回放上覆盖率很低；这是公开观测信息不足，不是实现漏项。后续如要减少 mask，需要引入引擎侧 oracle 或更保守的 UNK 目标，不能从当前 replay 直接补出精确初始奖赏。

## 复现命令

```bash
# 1. 生成卡牌 AST（1431 张）
python3 -m cardgen parse-cards \
  --csv /home/zhang/code/kaggle/the-pokemon-company/port_repo/data/EN_Card_Data.csv \
  --out cards --report data/card_ast_report.json

# 2. 训练 CardProgram Transformer 并生成静态 cache（小模型，CPU 即可）
/home/zhang/venvs/ptcg-torch214/bin/python3.10 scripts/build_card_cache.py \
  --steps 1200 --out-dir data/card_cache

# 3. 物化小切片
/home/zhang/venvs/ptcg-torch214/bin/python3.10 scripts/materialize_bc_slice.py \
  --episodes-per-category 1 --output-dir data/bc_materialize/slice_v0
```

## 当前限制

1. CardProgram Transformer 先用了 **masked node-feature reconstruction** 做离线自监督预训练；这只是一个可运行的首版 cache 目标，不等于最终卡牌语义质量评估。
2. AST 文本解析 v0 覆盖了 1,431 张卡、1,718 条 effect 文本，effect type fallback 为 0；但条件/目标/数值仍有很多以 `text` 保底，尚未达到“完整 DSL 语义”的最终标准。
3. 小切片只有 14 个 episode，不能用来做容量/收敛结论。
4. 尚未实现训练循环和 loss；本步骤只完成了输入与标签物化。
