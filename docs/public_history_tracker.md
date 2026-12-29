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

Engine 的日志并非从一局开始持续累计，并且存在非前缀重叠。**非前缀重叠无法仅凭日志内容区分“重复投递”与“合法的再次发生”**；日志没有 event id/cursor。当前实现只保证 exact / prefix / suffix-prefix 安全去重，非前缀重叠仍是已知风险；若要彻底解决，需要引擎提供日志游标或事件 id。

## 5. `max_public_hand`

- `max_public_hand > 0`：`public_to_hand` 仅保留最近 N 条；
- `max_public_hand <= 0`：不限制 `public_to_hand`；
- `known_hand` / `uncertain_hand` 属于当前状态，不做截断；
- `_hand_order` 只保留当前 `known_hand`；
- `events` 由 `max_events` 限制。

## 6. 已接入 Tokenizer / 模型输入

`PublicHistoryTracker.summary()` 现在由 `bcdataset/tokenizer.py` 编码为四类非 option state token：

- `HISTORY_SUMMARY`（7）
- `HISTORY_CARD`（8）
- `HISTORY_GROUP`（9）
- `HISTORY_EVENT`（10）

uncertain group 的候选牌通过 `history_member` 边指向 group。history token 使用空闲 dynamic slots 47–49、52–62，并受 `MAX_STATE_TOKENS=192` 的总状态预算约束。模型主干不需要改：history token 参与 JointEncoder self-attention，并进入 prediction heads 使用的 pooled state。

适配后的结构图见 `docs/assets/model_history_architecture.png`（源文件 `.svg`）。
