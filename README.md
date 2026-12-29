# kaggle_pokemon

新一代宝可梦训练工程。

整体路线与阶段门见 [docs/SOLUTION.md](docs/SOLUTION.md)。下面只定义 **v0 模型架构与接口**：这一版先不训练、不物化帧，用来对齐“模型长什么样、预测头怎么接进去、尺寸怎么改”。

---

## 模型架构 v0（待评审）：Card-aware Transformer Policy & Value Network

![CAT-PV v0 模型结构](docs/assets/model_architecture.png)

可编辑源文件：[docs/assets/model_architecture.svg](docs/assets/model_architecture.svg)

> 上图为 baseline v0（未含 PublicHistoryTracker）；当前代码以下面的适配后结构图为准。

当前 P0 输入与模型结构（含引擎原生 / CAT-PV / 旧 Dipam 对照；绿色为原生 obs，蓝色为静态卡表，橙色为公开衍生的 tracker/特征，红色为隐藏真值/标签）：

![当前 CAT-PV 输入与模型结构](docs/assets/model_current_input_architecture.png)

可编辑源文件：[docs/assets/model_current_input_architecture.svg](docs/assets/model_current_input_architecture.svg)

> 当前输入为 `input_dim=320`、`num_token_types=14`；P1 effect state 尚未接入。旧版 history token 路径图保留为 [docs/assets/model_history_architecture.png](docs/assets/model_history_architecture.png)。

**一句话**：把卡牌 DSL 节点图经 CardProgram Transformer 压成语义缓存；对局时把状态、附着、上下文和“每个合法选项一个 token”拼成一个序列，用全局自注意力 + 类型化关系消息传递的 Joint Encoder 联合编码；策略头是“指向选项 token 的自回归多选解码器 + STOP”，价值头从 ROOT 读出；另加一组隐藏信息/意图预测头，其输出可压成 belief token 回喂 encoder。

### 1. 设计假设与边界

- **Encode structure. Learn strategy.** 卡牌文本不直接塞成一个向量，而是从引擎 DSL 拆成 `CARD / ATTACK / ABILITY / EFFECT / TARGET / CONDITION` 节点和带类型的边，让结构信息在表示层保留下来。
- **不把手抠策略特征当主输入。** 动态状态只提供可观测事实（区域、HP、伤害、计数、合法选项等）；条件、目标、顺序、持续效果通过 DSL 结构和关系边表达。
- **合法信息与隐藏真值分层。** 策略、价值和预测头的 forward 只读合法可观测信息；对手手牌/牌库/奖赏等隐藏真值只作为训练 loss 的标签，不以任何形式进入 forward。
- **为尺寸扫描而设计。** token 方案、数据、目标函数、预测头接口固定，只改 `d / layers / heads / ffn` 等容量旋钮；这样不同尺寸的 BC 结果才可比。

本工程与 Dipam token-transformer 的差异见第 7 节。与 14th 骨架的关系是：沿用其规模档位和自回归 decoder 思路，但输入表示、动作表示和预测头接口是新的。

### 2. 输入与 Token 设计

#### 2.1 静态卡牌知识：DSL 图 → 语义缓存

每张卡的定义在离线阶段构造成一个有向图，例如：

- 节点：`CARD`、`ATTACK / ABILITY`、`EFFECT`、`TARGET`、`CONDITION`；
- 边：`has_attack / has_ability`、`cost`、`deals`、`targets`、`applies`、`modifies`、`triggers`、`evolves_from`、`order` 等。

一个小的 **CardProgram Transformer** 在这张图上做 self-attention + relation mixing，输出每个节点的表示。运行模型只查缓存：

| 缓存字段 | 来源 | 用途 |
|---|---|---|
| `CardVec` | 卡牌节点 / 卡牌级池化 | 实体、手牌、选项的卡牌身份 |
| `SourceVec` | 招式 / 特性节点 | 招式、特性相关选项和效果帧 |
| `EffectVec` | 效果节点；在完整 DSL 图上由 `TARGET` / `CONDITION` / `cost` 等节点和边共同上下文化 | 效果语义、选项指向的效果 |

约束：

- 缓存只依赖卡牌定义，**不依赖对局**；离线预计算，对局时只做查表。
- 第一版把缓存作为输入表，**不在每个训练 step 里重跑 CardProgram Transformer**；后续如需联合训练卡牌编码器，用周期性刷新缓存的接口扩展，不改变本文件里的 token schema。
- 解析覆盖率 ≥ 99% 是数据前置门（见 SOLUTION.md）；无法解析的卡走 fallback 向量，并在 cache 里带上 `parse_ok` 标记。
- 卡牌文本的“手工关键词 / 文本 PCA”不作为主通道。
- **不是先压缩再编码**：CardProgram Transformer 的输入是完整的卡牌 DSL 图（全部节点和边，one token per node）；`EffectVec` 是效果节点在图编码后的表示，不是旧的文本 PCA / 整卡手工摘要。若某类选项需要直接引用目标区或条件，可把对应节点也缓存为 `TargetVec / ConditionVec`（v0 先作为可选缓存字段）。
- 运行时缓存仍是固定维度（表示形式），但信息损失来自嵌入维度，不是旧路线的文本压缩；v0 不把整张效果的节点序列展开进 Joint Encoder。

#### 2.1.1 示例：Ting-Lu 的卡牌 AST → 节点图

以引擎卡表解析出的 Ting-Lu 为例（保留两个招式；这张卡没有 ability）：

```yaml
card:
  name: Ting-Lu
  hp: 140
  stage: BASIC
  type: FIGHTING

attacks:
  - id: ground_crasher
    name: Ground Crasher
    cost:
      - type: FIGHTING
        count: 1
    base_damage: 30
    effects:
      - type: CONDITIONAL
        condition:
          type: EXISTS
          entity: STADIUM
          zone: PLAY
          bind: stadium
        then:
          - type: DAMAGE
            target:
              player: OPPONENT
              zone: BENCH
              selector: EACH
            value: 30
            apply_weakness_resistance: false
          - type: DISCARD
            target:
              ref: stadium
        else: []

  - id: hammer_in
    name: Hammer In
    cost:
      - type: FIGHTING
        count: 2
      - type: COLORLESS
        count: 1
    base_damage: 110
    effects: []
```

语义节点化后（one token per node；`bind / ref` 在编译时归一化成同一个目标节点）：

```text
CARD Ting-Lu {hp: 140, stage: BASIC, type: FIGHTING}
├─has_attack─> ATTACK ground_crasher {base_damage: 30}
│   ├─cost─> COST {FIGHTING: 1}
│   └─has_effect─> EFFECT E_cond {type: CONDITIONAL, else: []}
│       ├─condition─> COND C1 {type: EXISTS, entity: STADIUM, zone: PLAY, bind: stadium}
│       │                └─binds─> TARGET T_stadium {entity: STADIUM, zone: PLAY}
│       ├─then[1]─> EFFECT E_dmg {type: DAMAGE, value: 30, apply_weakness_resistance: false}
│       │               └─target─> TARGET T_bench {player: OPPONENT, zone: BENCH, selector: EACH}
│       └─then[2]─> EFFECT E_discard {type: DISCARD}
│                       └─target(ref: stadium)─> T_stadium
└─has_attack─> ATTACK hammer_in {base_damage: 110}
    ├─cost─> COST {FIGHTING: 2, COLORLESS: 1}
    └─has_effect─> (none; effects: [])
```

要点：

- `bind: stadium` 和 `ref: stadium` 保留“同一个 Stadium”的语义；编译到图时归一化到同一个 `T_stadium`，不是两个独立对象。
- `base_damage`（打 active）和 `E_dmg`（条件成立后额外打 bench）分开；`apply_weakness_resistance: false` 是 `E_dmg` 的字段。
- `CONDITIONAL` 是附加效果的分支条件，不改变攻击本身是否合法；条件为假时 then 分支不执行。
- `Hammer In` 虽然没有 effects，仍有自己的 `ATTACK` 和 `COST` 节点，不会因为 `effects: []` 而消失。
- 缓存：`CardVec(Ting-Lu)`、`SourceVec(ground_crasher)`、`SourceVec(hammer_in)`、`EffectVec(E_cond / E_dmg / E_discard)`。
- 两个招式都合法时，各生成一个 option token，共享 `CardVec(Ting-Lu)`，但 `SourceVec / effect_refs` 不同。

#### 2.2 当前决策：动态 token

当前决策构造一个带类型的 token 集合：

| token | 一个 token 代表什么 | 内容 | 关键关系 |
|---|---|---|---|
| `ROOT` | 整个局面的全局根（1 个） | 回合/阶段/计数/奖赏与牌库数/选择统计/本回合动作标记等 | 被所有 token 关注；是 value 的读出 |
| `E` | 一个实体（场上宝可梦、手牌、弃牌、被查看的牌） | `CardVec` + HP/伤害/区域/归属/状态/招式条件等动态字段 | 宿主/附着、进化链、指向目标 |
| `T` | 一个附着物（能量、工具、进化前身） | `CardVec` + 附着类型/数量等 | 到 host 的 `attachment` 边；可作为搜索目标 |
| `CTX` | 上下文项（选择根、效果帧、牌库条目、修饰器、回合事实） | 类型相关字段 + `CardVec` / `EffectVec` 指针 | `effect-frame → target/condition`、`modifier → entity` 等 |
| `OPTION` | **一个合法选项**（A / B / C …） | `option_type` + `CardVec`/`SourceVec`/`EffectVec` 指针 + 目标指针 + 数量字段 | 指向选项所涉及的卡牌、来源、效果和目标 |
| `STOP` | 终止符（1 个，独立于合法选项） | 可学习的 type embedding | 由 action decoder 与合法选项一起打分 |
| `HISTORY_SUMMARY` | PublicHistoryTracker 的全局摘要（1 个） | hand/known/unknown、group min/max、deck return、action count、history_trusted | 无；是 history block 的读出锚点 |
| `HISTORY_CARD` | 已知对手手牌或 uncertain group 的候选牌 | `CardVec` + known/candidate 标记 | candidate 经 `history_member` 指向所属 group |
| `HISTORY_GROUP` | 一个 uncertain hand group | min_remaining / max_remaining / candidate count | 被其候选牌以 `history_member` 指向 |
| `HISTORY_EVENT` | 最近的公开事件（牌库返回、动作历史等） | card/attack 指针 + from/to/owner/kind | 无 |
| `MY_UNSEEN` | 我方牌库/奖赏池中尚未见到的牌（按牌 id 计数） | `CardVec` + count | 无 |
| `MY_PRIZE_KNOWN` | 已确定的自己奖赏卡多重集 | `CardVec` + count | 无 |
| `OPP_REVEALED` | 公开揭示过的对手牌库/牌 | `CardVec` + count | 无 |

要点：

- **按合法选项逐个建 token**，不是固定的 64 维动作槽。合法选项数量可变，每个选项都自带指向状态/卡牌/效果/目标的指针；动作解码器按指针读取对应表示。
- `STOP` 是单独的 1 个 token，不占合法选项 token 的额度。
- 重复牌可按“卡牌 ID + 计数”折叠；等价选项可以在数据编码层按等价类合并，再映射回原选项索引（不改变 token schema，v0 先预留）。
- 联合输入序列不设绝对位置编码（是一个带类型/关系的集合）。选择顺序只存在于 action decoder 的 `selected prefix` 中。
- 容量先按：**状态/上下文 ≤ 192（含 ROOT 与 HISTORY tokens）+ 合法选项 ≤ 64 + STOP 1 → 总上限 257**；当前 slice_v0 实测 max_len=122。所有上限写在配置里。
- 所有 token 经同一个线性投影进入 encoder；padding 统一用 mask。

典型序列：

```text
[ROOT] [E ...] [T ...] [CTX ...] [HISTORY ...] [A] [B] [C] ... [STOP]
```

#### 2.3 输入侧明确不做的事

- 不在 forward 里放 oracle 块（对手手牌/牌库/奖赏的真值）。
- 不把上一帧预测结果的 ground truth 当输入；预测头输出作为输入时只能是它自己的预测分布。
- value head 不读 oracle；本设计不采用 oracle critic。

### 3. Joint Encoder

**输入投影**：每个 token 的“静态 cache 查表 + 动态字段 + 类型/角色嵌入”投影到 `d`。关系边作为 encoder 每层的结构化输入，不与全局注意力二选一——两者都做。

**每层 Joint Block**（pre-LN，残差）：

1. **Global self-attention**：所有状态、上下文、合法选项（以及后面注入的 belief token）互相可见，mask 掉 padding。
2. **Relation Mixer**：只沿类型化边传消息，补齐全局注意力不显式建模的图结构。对节点 `i`：
   - 边 `j → i`（类型 `r`）的消息：`m_ji = W_msg · h_j + e_r`；
   - 按边类型/入边做 mean aggregation；
   - 经 gated residual 加回节点表示。
   这是轻量消息传递，不是另一套全连接注意力；典型边是 `host/attachment`、`pre-evolution`、`option → card/source/effect/target`、`effect-frame → target/condition` 等。
3. **Feed-forward (MLP)**。

配置是 `enc_layers` 层（原型 10 层），并且为预测头接口切成两段：

- **前 `pre_belief_layers` 层**（原型 6 层）：只编码 observable tokens；
- **后 `enc_layers - pre_belief_layers` 层**（原型 4 层）：接收 belief tokens，与其余 token 联合编码。

**输出**：`H_state`（ROOT/实体/附着/上下文）、`H_option`（合法选项 + STOP）、`H_belief`（若开启注入）。其中：

- `H_option` 是 action decoder 的 cross-attention memory；
- `ROOT` 的最终表示是 value head 的读出；
- 状态/上下文 token 的表示供预测头读取。

### 4. 动作头：自回归多选

**Action Decoder**（原型 3 层，`d` 与 encoder 同宽）：

- **输入 1**：encoded memory 中的 `H_option`（合法选项 + STOP）。
- **输入 2**：`selected prefix`——已选选项序列（初始为空），带 pick 位置/因果掩码。
- 每层：prefix 上的 **causal self-attention** + 对 `H_option` 的 **cross-attention** + FFN。
- 每一步输出对“所有合法选项 + STOP”的分数；经由 **selection mask** 屏蔽重复选择、超出 `min/max` 数量、以及当前不合法的项；再做 categorical 采样或取 argmax。
- 选中后把该选项追加到 prefix，继续，直到选中 STOP 或达到数量上限。

这使一个 select 的多选问题被统一为：

```text
prefix = []
loop:
    logits = decoder(prefix, H_option)[masked options + STOP]
    pick ~ softmax(logits)
    if pick == STOP or len(prefix) == max: break
    prefix.append(pick)
```

训练细节（不在本轮实现）：

- BC：用回放中的真值 pick 序列 + STOP 做 teacher forcing；loss 是对整条“pick 序列 + STOP”的负对数似然（可按原 select 的长度归一）。
- PPO：用采样序列的 log-prob，行为策略与当前策略的序列概率按同样方式计算。
- 推理：`H_option` 的 cross-attention KV 可在 prefix 内复用，prefix 的 causal KV 也可缓存；多选不需要重跑 joint encoder。
- 等价选项若已折叠，STOP/选择结果映射回原引擎索引。
- 单选项 select 也统一成“1 个 pick + STOP”的序列。

为什么不是固定动作槽：合法选项集合可变；多选需要表达“选哪些、什么顺序、何时停”；每个选项一个 token 还能把选项字段和它指向的实体/卡牌/效果直接绑定。

### 5. 价值头

- 读出：最终 `ROOT` 表示 → 2 层 MLP → `V(s)`（expected return）。
- **盲**：只看策略也看得到的 token，不接 oracle、不接隐藏真值、不接预测标签。
- 训练：BC 阶段可做一个小权重的 value 辅助 loss（可选）；PPO 阶段作为基线/advantage 的 value head。
- 与 Dipam 的 oracle critic 不同：本设计不建 oracle critic。预测头也不是 critic 的替代品；它只预测“合法可见信息能推出的隐藏量”，且输出回喂前有独立接口/开关。

### 6. 预测头与 belief 输入接口（本版新增）

#### 6.1 预测目标（v0 先做这些）

| 预测头 | 目标 | 输出形式 | 标签来源 | 缺失/未知处理 |
|---|---|---|---|---|
| `opp_hand_counts` | 对手手牌逐卡计数（当前输入不暴露对手已知手牌，因此等同于未知部分） | 逐卡计数 / 概率（`softplus`，再归一化给 belief pool） | 双视角回放的 oracle 对手手牌，UNK 用 card id 0 | 标签不可得处 mask |
| `opp_deck_counts` | 对手剩余牌库构成 | 逐卡计数 / 概率 | oracle 对手牌库，UNK 用 card id 0 | 同上 |
| `opp_prize_counts` | 对手奖赏卡构成 | 逐卡计数 / 概率 | oracle 对手奖赏，UNK 用 card id 0 | 同上 |
| `opp_next_action_type` | 对手下一次决策的首个 pick 类型 | 对 option type 类别的 categorical | 回放中下一次对手决策 | 对手不再行动/对局结束则 mask |
| `threat` | 对手下一回合能否斩杀我方 active（或等价的下一回合威胁） | 二分类概率（可扩多标签） | 由回放/引擎下一状态推导 | 标签不可靠则 mask |

说明：

- 手牌/牌库/奖赏的“逐卡计数”是模型对隐藏量的信念，不是 oracle 直通。已公开的已知手牌/牌可以显式地从标签里减去；如果要预测全量而不是未知量，也可以把标签定义为全量，由 loss 设计决定，接口不变。
- 下一动作类型和威胁是“意图/风险”头，用来给策略提供短程预测信号；它们是否真的有用，要按 SOLUTION.md 的消融纪律验证。
- 本轮不实现、也不在架构上强依赖“己方隐藏奖赏”之类的额外预测头；后续要加，只需注册新 head。
- **第一版启用顺序**：接口上保留 5 个 head；实际首批按标签可得性启用 `opp_hand_counts`、`opp_next_action_type`，再启用 `opp_deck_counts` / `opp_prize_counts`，最后 `threat`。任何 head 的标签覆盖不够就先 mask 或关闭，不阻塞 BC 基线。

#### 6.2 belief 输入接口的数据流

预测头放在 **Joint Encoder 的前后两段之间**：

> 注意：这里不是把预测结果放回 layer 0 的最顶层输入。预测头需要 encoder 前半段的表示，所以 belief token 在 layer `L_pre` 之前注入；若想让预测在 layer 0 进入，需要上一帧的 belief 或额外再做一遍 encoder，v0 不采用。

```text
observable tokens
      │
      ▼
Joint Encoder layers 0 .. L_pre-1        (原型前 6 层)
      │
      ├──► Prediction heads: predict(...) ──► 预测输出（供 loss，也可供分析）
      │
      ├──► summarize(pred) ──► BeliefAdapter ──► K 个 belief token
      │                                              │
      │                                              ▼
      └──────────────────────────────► Joint Encoder layers L_pre .. L-1
                                              (原型后 4 层)
                                                   │
                                                   ▼
                                             H_state / H_option / H_belief
```

- 预测头读取 `layers 0..L_pre-1` 的 ROOT 与状态/上下文 token 表示（ROOT 已通过注意力汇总合法选项信息）；不读 oracle，也不读取任何隐藏真值。
- 每个 head 先把预测输出压成一个 summary，例如：
  - 逐卡分布：`Σ p(c) · CardVec[c]` + 熵 / 总未知数 / 最大概率；
  - 下一动作类型：`Σ p(y) · ActionTypeEmb[y]` + 熵；
  - 威胁：概率 + 熵。
- `BeliefAdapter` 对每个 head 做一个小 MLP，投影到 `d`，加上 head/type embedding，形成 **K 个 belief token**（默认 K = head 数 = 5）。
- belief token 在 **layer `L_pre` 之前**作为额外 token 拼进序列，然后和原有 token 一起过剩余层；不是旁路加到 logits 上。

#### 6.3 注入开关与训练纪律

配置提供三种模式：

| 模式 | 行为 | 用途 |
|---|---|---|
| `off` | 不生成/不注入 belief token；预测头可照常训练 aux loss | 最干净的 BC 基线 |
| `stopgrad` | 生成 belief token；对预测输出做 stop-gradient 后再进 adapter/encoder | 先验证“预测信息有用”，避免预测头被策略 loss 带偏 |
| `joint` | belief token 路径端到端可微 | 后续实验；需更小学习率/门控 |

- 每个 head 的 gate 初值为 0（或 adapter 输出乘一个可学习标量 gate），让模型从“不注入”附近稳定起步；`off` 模式则完全跳过。
- 预测头 loss 的权重按 `L = L_action + λ_v · L_value + Σ_h λ_h · L_head`；`λ_h` 先做 0 / 0.05 / 0.1 / 0.2 小网格，`λ_v` 视 BC/PPO 阶段再定。
- **预测头本身是否参与 optimizer step**：`λ_h > 0` 时 head 参数会收到 `L_head` 的梯度并更新；`injection=joint` 时，`L_action / L_value` 也会经 belief token 反传到 head。`injection=off / stopgrad` 时，policy/value 的梯度不会经 belief 路径更新 head；如果同时 `λ_h = 0`，head 就没有有效梯度。
- **aux loss 是否更新主干**：由独立的 `aux_detach` 控制，不要和 `injection` 混在一起。默认 `aux_detach: true`：`L_head` 只更新 head，不反传 encoder；设为 `false` 后，`L_head` 也训练共享 encoder。由于预测头读的是前 `L_pre` 层，`aux_detach=false` 的 aux 梯度主要反哺前段；后段由 action/value 及（开启时的）belief 路径训练。
- 实现上 `aux_detach` 只切断 `L_head` 回传 encoder 的路径；belief 路径的梯度仍由 `injection` 控制。`injection=joint` 时，action/value 的梯度可以经 belief token 回到 prediction heads 和 encoder；`stopgrad` 则在 adapter 输入处切断。
- **隐藏真值只进 loss**：oracle 块、下一帧标签、威胁标签都不能作为任何前向输入。
- value head 继续盲；不因为加入预测头而给 value 开 oracle 通道。
- 若 heldout 行动准确率/NLL 没有收益，直接保持 `off`，不要为了“结构完整”硬开。

#### 6.4 接口形态（实现时按这个签名落地）

```python
class PredictionHead(nn.Module):
    def predict(self, ctx) -> dict[str, Tensor]:
        """只读合法可见表征；返回供 loss 和 belief pool 用的预测。"""

    def summarize(self, pred) -> Tensor:
        """把一个预测压成固定宽向量；不做 oracle/target 查表。"""

    def loss(self, pred, target, mask) -> Tensor:
        """标签缺失处 mask；target 只在本函数内使用。"""


class BeliefAdapter(nn.Module):
    def forward(self, summaries: list[Tensor]) -> tuple[Tensor, Tensor]:
        """返回 tokens [B, K, d] 和 token_mask [B, K]。"""


class JointModel(nn.Module):
    def forward(self, tokens, token_mask, relations, *, mode="off"):
        # 1) encoder[:L_pre] over tokens
        # 2) heads.predict / summarize / loss
        # 3) mode != "off": adapter -> belief tokens inject before encoder[L_pre:]
        # 4) encoded memory -> action decoder (prefix loop) + value head
        ...
```

具体张量命名可以在写代码时调整，但“**预测头只读可见表征、标签只进 loss、belief token 在 encoder 中间注入、每种注入模式可切换**”是接口约束。

### 7. 与 Dipam token-transformer 的主要差异

参考的 Dipam 设计：`the-pokemon-company/port_repo/docs/model.md`。

| 方面 | Dipam token-transformer | CAT-PV v0 |
|---|---|---|
| 观测 | 10944 维 flat float32；token 带 56 维手抠动态特征 | DSL 卡牌图 + 类型化 token；动态字段更少，结构/关系承担语义 |
| 卡牌知识 | 静态手工特征 + 冻结文本 PCA 通道 | CardProgram Transformer 离线语义缓存（Card/Source/Effect） |
| 动作表示 | 固定 64 槽，对槽位标量打分；多选拆成逐 pick 的重复 forward | 每个合法选项一个 token + 自回归 prefix/STOP decoder；多选序列化 |
| 策略主干 | transformer token 集 + option scorer；无单独 action decoder | Joint Encoder 编码状态与选项，再由独立 action decoder 做 cross-attention |
| 价值头 | blind value + 训练用 oracle critic（默认 oracle-V 做 GAE） | 只有 blind value；不建 oracle critic |
| 预测头 | `aux_hand` / `aux_prize`，不把预测回喂给策略 | 隐藏信息/下一动作/威胁预测头 + 可开关的 belief token 输入接口 |
| 规模 | 4.47M（d=256/4 层/8 头） | 原型 16M（d=256/10 enc 层/3 dec 层/8 头）；可配尺寸阶梯 |

### 8. 尺寸配置

**所有尺寸都是构造参数，不能硬编码进模型文件。** 第一版目标是把 `prototype_16m` 做到约 16M 参数；实现后要用参数统计打印实际值，并在 checkpoint 中保存完整 `ModelConfig`。

建议先留这几档（`heads` 都要能整除 `d`；`ffn` 约为 4×`d`）：

| preset | d | heads | enc layers | dec layers | ffn | 目标/说明 |
|---|---:|---:|---:|---:|---:|---|
| `probe_4m` | 144 | 4 | 6 | 2 | 576 | 实测 4.24M，BC 容量下限探针 |
| `prototype_16m` | 256 | 8 | 10 | 3 | 1024 | **第一版原型**，实测 15.24M（目标 ~16M） |
| `probe_32m` | 384 | 8 | 10 | 3 | 1536 | 实测 32.29M，看 BC 是否还有容量收益 |
| `ref_large` | 512 | 8 | 10 | 3 | 2048 | 实测 56.06M；对齐图中 / 14th 的参考大档结构，不在第一版训练 |

> 图中的 “117M configuration” 是上游参考标注；本工程不把 117M 当作硬性数字。以上实测值包含 trunk、action decoder、value head、prediction heads 与 belief adapter；离线 card cache 不计入运行模型参数。

建议配置骨架：

```yaml
model:
  d: 256
  heads: 8
  ffn: 1024
  enc_layers: 10
  dec_layers: 3
  pre_belief_layers: 6
  input_dim: 320
  num_token_types: 14
  max_state_tokens: 192
  max_option_tokens: 64          # 合法选项；STOP 单独 1 个
  card_node_dim: 128
  relation_types: [host, attachment, pre_evolution, option_source, option_target, effect_target, modifier, other, history_member]
  prediction:
    enabled: true
    injection: off               # off | stopgrad | joint
    heads: [opp_hand_counts, opp_deck_counts, opp_prize_counts, opp_next_action_type, threat]
    belief_tokens: 5
    belief_gate_init: 0.0
    aux_detach: true             # true: L_head 只更新 head；false: 也反哺共享 encoder
```

**BC 信息保留 / 容量扫描的用法**：固定 token 方案、静态 cache、数据切分、目标函数和 batch；只改 `d / heads / enc_layers / dec_layers / ffn`。每个尺寸记录：

- held-out 的 action NLL、top-1 exact option accuracy；
- 多选序列的 exact match / STOP 时机准确率；
- 按 select 类型（PLAY / ATTACH / EVOLVE / ATTACK / RETREAT / 其他）的分解；
- 若后续做 PPO，再额外记录对 BC held-out 的 KL/accuracy 作为“BC 信息遗忘”指标。

这样可以把“容量对 BC 的拟合/保留”与“预测头是否有效”分开看，不会把多个改动混在一起。

### 9. 本版默认值与待确认

我先按下面的默认值写进配置；如果和你的理解不一致，优先改这些：

1. **Token 上限**：状态/上下文 ≤ 192 + 合法选项 ≤ 64 + STOP 1，总上限 257。
2. **原型尺寸**：`d=256 / 8 heads / 10 enc 层 / 3 dec 层 / ffn=1024`，前 6 层后注入 belief；预测头 5 个。
3. **静态 cache**：第一版冻结作为输入查表，不在训练 step 里重跑 CardProgram Transformer；card encoder 的联合训练/缓存刷新留接口，不放进第一版原型。
4. **预测头**：先做对手手牌/牌库/奖赏 + 下一动作类型 + 威胁；`injection` 默认 `off`，`aux_detach` 默认 `true`（先只训练 head、不反哺 encoder），先拿干净 BC 基线，再按 `off → stopgrad → joint` 和 `aux_detach false` 做消融。
5. **value**：blind，不做 oracle critic；BC 阶段 value loss 是否加、权重多少，等 BC 基线跑通后再定。
6. **实现顺序**：卡牌 AST 生成器 `cardgen`、文本→AST parser、CardProgram Transformer/cache、BC tokenizer 与隐标签抽取、小切片物化已落地；下一步是训练循环/损失函数，再做全量物化。仍不训练、不做全量帧物化。

---

## 卡牌 AST 规则生成器（cardgen）

工具入口：`python3 -m cardgen`。

输入是 2.1.1 的 card AST YAML（`card` + `attacks` / `abilities` / 顶层 `effects`）；输出是 `cat-pv.cardgraph.v0` 的 graph JSON（nodes / edges）。它生成的是**结构化图**，不生成 CardProgram Transformer 的 embedding cache；cache 向量仍由离线 CardProgram Transformer 产出。

```bash
python3 -m cardgen validate examples/cards/tinglu.yaml
python3 -m cardgen build examples/cards/tinglu.yaml -o out/tinglu.graph.json
python3 -m unittest discover -s tests -v
```

覆盖范围：

- flat AST 和 `card: {...}` + top-level `attacks / abilities / effects` 两种写法；
- `CARD / ATTACK / ABILITY / COST / EFFECT / CONDITION / TARGET` 节点；
- 边类型：`has_attack`、`has_ability`、`cost`、`has_effect`、`condition`、`binds`、`then`、`else`、`target`；
- `condition.bind` / `target.ref` 的作用域：bind 在当前条件的 `then` 分支内可见，`ref` 找不到时直接报错，不会生成“猜的”目标；
- effect 的通用结构键：`condition / target / then / else / effects`；
- 目前已显式列入规则表的 effect type 见 `cardgen/rules.py` 的 `KNOWN_EFFECT_TYPES`（含 `CONDITIONAL / DAMAGE / DISCARD / DRAW / SEARCH / HEAL / ...`）；其他 type 仍作为 EFFECT 节点做通用展开，但会产出 diagnostic；`--strict` 下直接报错。

扩展方式：

- 新 type 如果只用上述通用结构，直接写进 AST 即可；不想看到 diagnostic，可以在 `cardgen/rules.py` 的 `KNOWN_EFFECT_TYPES` 里加；
- 新 type 如果有特殊嵌套结构，修改 `cardgen/generator.py` 的 `_build_effect`，并在 `tests/` 里补一个示例；
- 每张新卡：写 `examples/cards/<card>.yaml`，然后跑 `python3 -m cardgen build ...`。

依赖：PyYAML。

注意：`cardgen/text_parser.py` 负责 engine card CSV 的自由文本 → AST 解析；`cardgen` 仍只吃已经结构化的 card AST。解析入口：

```bash
python3 -m cardgen parse-cards \
  --csv /home/zhang/code/kaggle/the-pokemon-company/port_repo/data/EN_Card_Data.csv \
  --out cards --report data/card_ast_report.json
```

当前 `cards/` 下是全部 1,431 张卡的 YAML；1,718 条 effect 文本都有 effect type（`TEXT` fallback = 0）。但这只是 v0 结构解析：条件/目标/数值仍有不少是 `text` 保底，不等于完整 DSL 语义已验收。

---

## CardProgram cache 与数据物化（v0）

- `cardcache/`：节点特征（256 维）、CardProgram Transformer、静态 cache 构建。
- `scripts/build_card_cache.py`：离线训练小型 CardProgram Transformer（首版用 masked node-feature reconstruction 做自监督预训练），输出 `data/card_cache/{model.pt,cache.npz,metadata.json}`。
- cache 字段：`card_vecs / attack_vecs / skill_vecs / card_effect_vecs / card_skill_vecs`，每项 64 维；卡牌 1,431、engine attack 1,755、engine skill 478 全部映射成功。
- `bcdataset/tokenizer.py`：obs + tracker → 320 维 token content（CardVec64 + SourceVec64 + EffectVec64 + dynamic128）、typed tokens、option mask、关系边；包含回合/先后手、能量类型、招式可支付性、weakness/resistance、retreat、tracker 池与动作历史等特征。
- `bcdataset/labels.py`：预测头隐标签抽取（对手手牌、奖赏/牌库、下一动作类型、下一回合实际 KO 代理）；`bcdataset/rounds.py` 处理 BO3 round 切分与 round 级结果。
- `bcdataset/history.py`：`PublicHistoryTracker`，把公开日志压缩成对手已知手牌、不确定候选组、牌库返回和可选动作历史，供 BC 输入特征使用。
- 小切片产物：`data/bc_materialize/slice_v0/`；说明见 [docs/bc_materialization_slice_2026-12-28.md](docs/bc_materialization_slice_2026-12-28.md)。
- **重要**：当前 replay 是 BO3，最多 3 个 round；不能按整份 replay 混用牌库/奖赏/胜负标签。物化按 round 切分，`value` 是 round 级 ±1，另存 match 级 ±1。
- 当前小切片 14 个 episode、4,014 帧；预测头 mask 覆盖率：opp_hand_counts 20.7%、opp_prize_counts 1.7%、opp_deck_counts 1.0%、next_action 92.4%、threat 84.5%。低覆盖不是漏物化，而是公开回放无法唯一还原隐藏真值。

---

## 模型实现 v0（catpv）

入口包：`catpv/`。

- `catpv/config.py`：`ModelConfig` 与尺寸预设
- `catpv/batch.py`：`TokenBatch` / `TokenType`
- `catpv/model.py`：`CatPVModel`，`encode()` / `forward()` / `greedy_decode()`
- `catpv/encoder.py`：`JointBlock` / `RelationMixer`
- `catpv/heads.py`：`PredictionHeads` / `BeliefAdapter` / `ValueHead`
- `catpv/policy.py`：`ActionDecoder` / `PointerScorer` / greedy decode
- `tests/test_catpv.py`：shape、参数计数、梯度、解码测试

`TokenBatch` 约定：

```text
content     [B, L, input_dim]   # 上游把静态 card/source/effect cache 与动态字段拼好
token_type  [B, L]              # ROOT / E / T / CTX / OPTION / STOP
role        [B, L]
mask        [B, L]              # 有效 token
option_mask [B, L]              # 合法选项 + STOP（静态候选集合）
edge_src / edge_dst / edge_type / edge_mask  [B, E]
min_count / max_count [B]       # 可选：host 选择数量约束
```

模型本身不查卡表或 card cache；这些由上游 data pipeline 填进 `content`。因此 cardgen / CardProgram cache / 动作数据管线可以独立演进，模型输入接口不变。

已实现的行为：

- `injection = off / stopgrad / joint`；belief token 在 `pre_belief_layers` 之后、后段 encoder 之前注入；
- `aux_detach` 只切 aux loss 到 encoder 的梯度；`injection` 控制 belief 路径；
- `joint` 下 action/value 梯度可经 belief token 回到 prediction heads 和 encoder；
- `stopgrad` 在 adapter 输入处断开 policy/value 到 heads 的梯度；
- `greedy_decode` 支持 no-repeat 选择直到 STOP，并可在采样/解码时按 `min_count` / `max_count` 屏蔽 STOP 或超额 option；
- `BeliefAdapter.gate` 的初值由 `ModelConfig.belief_gate_init` 控制（默认 0.0）。gate=0 时 joint 模式的 policy→head 梯度在第一个 step 为 0（gate 自身会先收到梯度）；如果要第一 step 就打开该路径，把 `belief_gate_init` 设为非零。
- 参数计数（`vocab_size=1432`，卡 ID 1..1431；`num_option_types=17`）：`probe_4m` 4,239,238；`prototype_16m` 15,241,002；`probe_32m` 32,290,730；`ref_large` 56,057,898。

测试命令（使用带 torch 的环境）：

```bash
/home/zhang/venvs/ptcg-torch214/bin/python3.10 -m unittest discover -s tests -v
```

当前 69 个测试通过。全量帧物化尚未执行（只做了小切片）。

## BC smoke test（小切片）

`scripts/train_bc.py` 是给 `slice_v0` 之类小物化切片用的最小 BC 训练脚本：

- 从 `episode_*.npz` 读取 token batch、teacher-forcing 的 `pick + STOP`、value 和预测头标签；
- 支持零 pick 帧、`min_count` / `max_count` 约束；
- 默认按 episode 级划分 train/val/test，避免同局泄漏；
- loss：policy CE + value MSE + 可选预测头（count Poisson、next-action CE、threat BCE，全部带 mask）；
- 输出 `train_log.jsonl`、`test_metrics.json` 和 `checkpoint.pt`。

```bash
/home/zhang/venvs/ptcg-torch214/bin/python3.10 scripts/train_bc.py \
  --data-dir data/bc_materialize/slice_v0 \
  --output-dir runs/bc_slice_probe4m \
  --preset probe_4m \
  --device cuda \
  --epochs 3 \
  --batch-size 8
```

本地 CPU smoke 已验证：完整 `slice_v0` 可加载（14 episodes / 4,014 frames），单 epoch 训练、`joint` injection、checkpoint 重载和测试评估均可跑通。全量 by_deck 物化尚未完成，届时需要改成分片/lazy loader。

