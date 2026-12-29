# PublicHistoryTracker（实现修订）

本文件记录 `bcdataset/history.py` 相对最初伪代码的必要修订，便于对照审阅。

## 1. 多 uncertain group 的 handCount 冲突

不再按遍历顺序先到先得。`enforce_hand_count` 同时处理所有 group：

```text
available = max(0, H - len(known_hand))
mins = [g.min_remaining for g in uncertain_hand]
maxs = [g.max_remaining for g in uncertain_hand]

if sum(mins) > available:
    emit hand_count_conflict
    # 用其他 group 的 upper bound 计算容量安全的下界，统一放宽
    mins_i = min(mins_i, max(0, available - (sum(maxs) - maxs_i)))

total_min = sum(mins)
for each group i:
    cap_i = max(0, available - (total_min - mins_i))
    max_i = min(maxs_i, len(candidates_i), cap_i)
    min_i = min(mins_i, max_i)
    if max_i <= 0 or candidates_i empty:
        drop(group_i)
```

该更新与 group 顺序无关，并保持：

- `sum(min_remaining) <= available`
- `min_remaining <= max_remaining <= len(candidates)`

## 2. `_group_caps`：容量上升时放宽 upper bound

原伪代码让 `max_remaining` 只降不升。实际在 `handCount` 从低值回升（例如 2 → 10）时，旧 group 的 upper bound 会被错误压低，甚至低于真实手牌中该 group 的数量。

实现记录每个 group 上一次的 `cap`：

```text
if cap_i > previous_cap_i:
    max_i = min(len(candidates_i), max_i + (cap_i - previous_cap_i))
max_i = min(max_i, len(candidates_i), cap_i)
```

这只放宽上界，不突破候选数或可用手牌容量。它仍是一个保守近似：从 HAND→DISCARD 离手的 group 其实不能在无公开日志的情况下回手，后续如需收紧，可在 `UncertainGroup` 上记录“是否可能经由牌库/奖赏返回”，只对可能回手的 group 放宽。

## 3. batch 中途新建 group 的 blind exit

blind exit 不再在整批日志前一次性预扣。按顺序处理每条 `MOVE_CARD_REVERSE(fromArea=HAND)`：

```text
for group in uncertain_hand_at_this_moment:
    group.min_remaining = max(0, group.min_remaining - 1)
    clamp_group(group)

if known_hand is non-empty:
    K = len(known_hand)
    create_uncertain_group(
        candidates=known_hand,
        min_remaining=max(0, K - 1),       # 当前这条 reverse 已计入
        max_remaining=min(K, hand_count),
    )
    clear(known_hand)
```

这样，同一批日志中由 `_invalidate_card_kind` 或前一条 reverse 新建的 group 会被后续 reverse 正确扣减。

## 4. 日志 batch 去重

当前处理顺序：

1. 与上一批非空日志完全相同 → 不重复消费；
2. 否则找上一批的 suffix 与新批的 prefix 的最大 overlap，只处理新增部分（覆盖 prefix extension 与 `[A,B,C,D] → [C,D,E,F]` 滑动窗口）；
3. 空日志不覆盖上一批基线。

本地 200 个 replay 的观测：

```text
same                    77,214
disjoint                69,224
prefix_extension           166
suffix-prefix overlap        4
any overlap, no prefix   1,472
```

Engine 的日志并非从一局开始持续累计，并且存在非前缀重叠。**非前缀重叠无法仅凭日志内容区分“重复投递”与“合法的再次发生”**；日志没有 event id/cursor。

当前实现把这类重叠分成两层统计：

- `content_overlap_count`：新 batch 与上一批有任何相同事件内容，但不属于 exact / prefix / suffix-prefix 边界对齐；
- `ambiguous_overlap_count`：上述共享事件中至少有一个**确实会进入 tracker 实际分支**。判断会检查 `playerIndex`、`fromArea`、`toArea`、`cardId`/`serial` 和 `record_actions`，而不是只看 log type。只有这一层会把 `history_trusted` 置为 `False`，并清空 known/uncertain/event 身份状态；本轮后续只保留公开 `handCount`，到 round reset 再恢复。

具体来说，self action、`MOVE_CARD_REVERSE` 且不是 HAND 出口（例如 DECK→HAND）、以及 tracker 不消费的 log type，都不会 taint 身份 history。没有引擎 cursor 时这仍是保守兜底，不等于根治；彻底解决仍需要引擎提供日志游标或事件 id。

## 5. `max_public_hand`

- `max_public_hand > 0`：`public_to_hand` 仅保留最近 N 条；
- `max_public_hand <= 0`：不限制 `public_to_hand`；
- `known_hand` / `uncertain_hand` 属于当前状态，不做截断；
- `_hand_order` 只保留当前 `known_hand`；
- `events` 由 `max_events` 限制。

## 6. 已接入 Tokenizer / 模型输入

新增的 `MY_UNSEEN` / `MY_PRIZE_KNOWN` / `OPP_REVEALED` token 来自 `bcdataset/deck_info.py`（decklist + 公开日志 tracker）；它们与 `HISTORY_*` 一起进入同一个 memory，并受 `MAX_STATE_TOKENS=192` 约束。

`PublicHistoryTracker.summary()` 现在由 `bcdataset/tokenizer.py` 编码为四类非 option state token：

- `HISTORY_SUMMARY`（7）
- `HISTORY_CARD`（8）
- `HISTORY_GROUP`（9）
- `HISTORY_EVENT`（10）

uncertain group 的候选牌通过 `history_member` 边指向 group。history token 使用空闲 dynamic slots 47–49、52–63（63 为 `history_trusted`），并受 `MAX_STATE_TOKENS=192` 的总状态预算约束。模型主干不需要改：history token 参与 JointEncoder self-attention，并进入 prediction heads 使用的 pooled state。

适配后的结构图见 `docs/assets/model_history_architecture.png`（源文件 `.svg`）。


## 7. `history_trusted` 与 history token 统计

`PublicHistoryTracker.summary()` 现在包含：

- `history_trusted`：本轮是否仍信任身份 history；
- `history_untrusted_reason`：首次不可信的原因（当前为 `non_prefix_log_overlap`）；
- `content_overlap_count` / `ambiguous_overlap_count`：两类日志重叠的累计计数。

`history_trusted=False` 时，tokenizer 只输出一个 `HISTORY_SUMMARY` token，保留 `opp_hand_count`，并设置 `D_HISTORY_TRUSTED=0`；不输出 known card / group / candidate / event identity token。

`tokenize_decision()` 的返回值新增 `history_stats`，记录：

- state token 截断前后数量、是否发生截断；
- summary / card / group / event 各类 history token 的生成数、保留数和丢弃数；
- 保留的 `history_member` 边数；
- history 是否可信；
- generator cap 统计：known / groups / candidates / events 各自的 before / kept / dropped，以及 candidate group 是否超过 4。

其中 `tokens_before` / `tokens_after` 是 generator cap 之后、192 state cap 之前的计数；`generator_caps` 单独记录 `MAX_HISTORY_*` 这一层的丢弃。两层的丢弃不能混为一谈。

Materializer 把这些字段写入 `frames.jsonl`，并在每个 episode 的 manifest `history_stats` 和顶层 `history_stats` 中汇总（含 `untrusted_frames`、`untrusted_seat_rounds`、`content_overlap_batches`、`ambiguous_overlap_batches`、`truncated_frames`、`generator_truncated_frames`、`generator_caps` 等）。

## 8. v0 事件范围

v0 明确不把 `Draw` / `DrawReverse` 和 self action 作为 `HISTORY_EVENT` token：

- 对手抽牌没有公开 cardId，手牌数量变化由 `opp_hand_count` / `unknown_count` 体现；
- 当前事件窗口最多 8 条，draw / self action 会挤占更有价值的身份/动作事件；
- `record_actions` 只记录 opponent action；self deck-return 事件仍会记录，但 self action 不额外生成 event token。

如果后续消融证明 draw / self action 的时序本身有增益，再单独增加 event kind，并评估是否需要扩事件预算。

## 9. DEVOLVE 的手牌处理

`DEVOLVE` 会把进化牌公开收回手牌，因此 tracker 在 `playerIndex == opp` 时：

- 若当前 `obs.current` 的公开区域（active/bench/discard/prize-visible 等）已经出现该 serial，则不再把它加入 `known_hand`；
- 若同一日志窗口中后续出现该 serial 从非 HAND 区域移到非 HAND 区域的 `MOVE_CARD/MOVE_CARD_REVERSE`，则从 `known_hand` 移除它，避免 rolling-window 重放的旧 DEVOLVE 造成虚假已知手牌；
- 处理 `DEVOLVE` 本身也会更新 `known_hand` / `public_to_hand`，并保留 action event（若 `record_actions=True`）。

在 200 个 replay 上用 visualize 仅做**离线校验**，该逻辑下 known_hand mismatch 为 0；训练/推理输入仍然不使用 visualize。
