# 重做方案：沿用 14th 骨架 + 我们的预期改动

> 整理日期：2026-12-28
> 目标：从旧 4.55M（手抠特征 + 64 维动作）路线转向“14th 骨架的新架构”，走可验证、可停损的分阶段重做。

---

## 0. 背景与目标

- 现状（旧路线）：
  - 旧 FX = `0904_9180_4m_4M`，public ≈ 1021；
  - 已确认的结构性短板：live Beldum-like 5.88%（1-16）；本地评估对手不具代表性（本地 70–90% vs live 6–13%）；Mixed 训练存在 9180 / 7e39 退化（多目标冲突）；
  - 旧路线的反向对手线（Beldum 专家、反向 PPO）反复：F1 未过、绝对资格 `PARTIAL_NOT_READY`、跨构筑迁移失败（a47a 13→13.7%）→ 走到平台；
  - 评估体系已重建：17 格 / 24 格 BO3 配对面板、预注册门、预算账本；physical starts 剩余约 415,523（已用 555,824；13,153 未核实保留；15,500 S1–S3 预留）。
- 决定：**按 14th 的骨架重做新架构训练**；旧 FX（及旧 4.55M 架构）保留为 baseline / 教师 / 对照组；评估基础设施沿用。
- 原则：先小切片同尺子验证，再放大；每阶段预注册；设停损门。

---

## 1. 照抄的 14th 骨架

### 1.1 Stage 1 —— Behavioral Cloning（BC）

- 数据：35 天公开回放（**双方视角**）、**最终 rating ≥ 1050**（不是对局当时的 rating——防“运气连胜”偏差，也把短命强 agent 捞进来）；
- 规模：177.1k 回放视角 → 12.4 万局 / 210 副牌 → **14.1M 决策**（每个 select 一帧：obs + 合法动作 + 实际选择）；
- 模型：**16M BC**（全部回放一起训，不是按卡组分开）；**2 epoch** → held-out exact action accuracy **77%**；34–128M 也只有 78%（+1pp，BC 已饱和）；
- 用途：**初始化 Stage-2 的 16 个原型专家**（全局一份 BC）。
- 注：BC 精度很快到平台（~77–78%），是后续走蒸馏/PPO 的原因。

### 1.2 Stage 2 —— Archetype Expert League + 蒸馏

- 16 个 archetype、79 套 deck list；
- **每个 archetype 一个 16M 专家**（全部从 BC 初始化），在联赛中对打冻结的对手池（expert pool evolving）：PPO 更新 → 晋级进 **immutable registry** → 每个 archetype 只保留一个 serving；
- 同时从专家 rollouts 的完整动作分布（**soft labels**）**蒸馏出 117M generalist**（→ 用于牌组评估 + Stage-3 初始化）。

### 1.3 Deck Selection

- Top-100 LB 的 archetype 份额 → 环境分布；
- **internal matchup evaluation**：用 117M generalist，**同一 policy 打两边**（控制驾驶员差异），算牌组对位矩阵；
- 选出互补的两副牌（Dragapult ex + Shaymin / Slowking）。

### 1.4 Stage 3 —— Single-Deck Specialization

- 锁定 deck list；从 117M generalist（或已训的 117M 专家）初始化 → 117M specialist；
- 对**冻结的 16 个 Stage-2 专家**做 PPO；
- **每 100 个 update，对 16 个专家各打 100 场**作为锚定评估（固定口径的进度尺）；
- 示例：Slowking 48%→76.4%（1600 updates，32×V100）；Dragapult ex+Shaymin 75.3%→78.5%（650 updates，64×V100）。

### 1.5 部署 —— Lethal proof search

- 只显示公开信息；隐藏牌不透明；硬币/对手回应按最坏情况；
- 预算 1 s / 250k 状态 / 深度 96；**不需要 value function**（只证“必胜”）；
- 证明了 → 执行 certified action；否则 → Transformer policy；
- 实测同回合斩杀转化率 96.5–100%（Dragapult 807/807，Slowking 708/734）；
- 之前试过 value-guided search，胜率下降，已弃用。

### 1.6 训练配方（PPO）

- 每 GPU 256 env × 128 步 = 32,768 steps/GPU/update；每 GPU minibatch 512–1024；4 epoch；clip 0.2；终局 reward ±1，γ=1，λ=0.99；对手 greedy；对手回合宏转换跳过；
- 稳定化：**Reference-KL 0.005 对 last-best**（只有 1,600 局锚定评估 macro win rate 提升 **>3pp** 才换 reference）；**Target-KL 0.01 每 update 早停**；**低 LR**（1e-5 / 5e-6，AdamW，warmup+cosine）；**大 global batch**（4× batch：89% vs 82%）；
- 规模：模型 117M（d=512，8 头，10 层）；BC/专家 16M；集群 32–64 张 V100。

---

## 2. 我们的预期改动（在 14th 骨架上改哪里、为什么）

### 2.1 直接沿用（不改）

- 训练流程：**BC → 原型专家联赛 + 蒸馏 → generalist → 单牌组专精 → 部署**；
- 训练配方：低 LR、Reference-KL to last-best + 3pp 门、Target-KL 早停、梯度累积做大 global batch、warmup+cosine、±1 reward、γ=1、λ=0.99、对手 greedy；
- 评估纪律：锚定评估只当进度尺，不给泛化结论；独立评估用 heldout；最终看 live。

### 2.2 改动 1：卡牌知识 —— 从「手抠特征 + 文本 PCA」改为「结构化（规则语义保留）」

现状：
- `card_static` 58 维（类型/HP/弱点/撤退/阶段…）+ `att_static` 15 维（伤害/费用/has_text）+ **冻结文本 PCA 128/64/64** + id emb；
- 效果只剩一段被压缩的向量 → 条件、目标区、顺序、例外、触发时机全丢（案例：Ting-Lu「Ground Crasher」的条件+后排+弃场地、Slowking「Seek Inspiration」复制招式、Cradily 抛硬币、Poltchageist 持续防护、Mist Energy 的“挡效果不挡伤害”）。

目标：
- 从引擎卡表/DSL 把每张卡拆成**节点图**（CARD / ATTACK / EFFECT / TARGET / CONDITION / 关系边）；
- **CardProgram Transformer**（self-attention + relation mixing）→ 离线 **semantic embedding cache**，打牌查表；
- 前提：DSL/文本 → 节点的解析覆盖率 ≥ 99%（剩余 fallback），并在 Stage 1 前做**解析覆盖率门**。

为什么：
- 「规则语义 = 决策相关语义」→ 结构保留 = 信息不丢；
- 解决本地的具体失效：条件伤害不建模、Mist 目标靠规则 guard、Slowking 顶牌靠手工 TOP 特征。

### 2.3 改动 2：动作表示 —— 从「固定 64 维位置打分」改为「每合法选项一个 token + 自回归多选 + STOP」

现状：固定 64 维动作空间（代表位打分 `q_mlp/score_mlp`），多选（选 k 张、顺序、STOP 时机）表达受限。

目标：
- 每个合法选项一个 token（option 字段 + 指针对 H 的引用）；
- **自回归 decoder**：逐 pick 打分 → selection mask（不重复/数量限制）→ 直到 STOP；
- 参考 14th 的 autoregressive decoder 与另一方案的 pointer-grounded options。

### 2.4 改动 3：对手隐藏信息预测头（**14th 也没有，这是我们自己的增量**）

目标（aux 预测头）：
1. 对手手牌构成（逐卡概率；标签：双视角回放中对方 seat 的 `hand` / 自对弈 oracle）；
2. 对手牌库剩余构成；奖赏卡分布（自己/对手；部分可得，需 logs 重建；不可得则 mask）；
3. 对手下一动作类型 / 威胁（下回合能否斩杀；由下一动作标签派生）；
4. 可选：对手关键卡概率（Boss's Orders 等）。

训练与使用：
- BC 阶段：`loss = CE_action + λ_aux · L_aux`（λ_aux 0.05–0.2，先小网格扫）；
- PPO 阶段：`loss = L_ppo + 0.5·L_value + λ_aux·L_aux`（λ_aux 0.05–0.1，可衰减）；
- 消融顺序：aux-only（detach/不 detach）→ 若有用 → 把预测分布做成 **belief token** 回喂输入；
- 纪律：**隐藏真值只进 loss，不进输入**；value head 保持 blind（**oracle critic 禁用**）；aux 没收益（λ=0 更好）就不做。

为什么：
- 14th 只有 known hand / known cards —— “对手隐藏信息 + 意图”是双方都缺的空白；
- 本地已有雏形（`opp_known_hand`、`opp_prize`、`aux_hand`），扩展成本低。

### 2.5 改动 4：规模映射（受单卡约束的缩小版）

| 角色 | 14th | 我们（计划） |
|---|---|---|
| BC 基座 | 16M（2 epoch，14.1M 帧） | **4.5M vs 16M 阶梯**（同数据对比，看曲线在哪饱和） |
| archetype 专家 | 16M × 16 | 同架构缩小版（16M 或更小） |
| generalist / specialist | 117M（32–64×V100） | **~20M 起**（可探 30–50M） |
| 硬件 | V100 32/64 卡 | 单 3090（≈1 张 V100 fp16）+ 32 核 CPU 评估机 |

- 数据：14th 14.1M 决策；本地 8,598 份回放 ≈ 百万级决策（先盘点）。**数据不够就先扩公开回放**（35 天、最终 rating ≥ 1050、双方视角）。
- 大 global batch：单卡用**梯度累积**（时间换），先扫临界 batch（512/1024/2048/4096）。

### 2.6 改动 5：评估——独立 heldout + per-cell 门（14th 锚定评估只当进度尺）

- 训练 bank：当前环境牌组 × 份额 × 最强驾驶员（槽位重复加权；跑起来后用 row/episode 计数器核实际份额）；
- **独立评估集**（不能进 bank）：
  - 驾驶员级 heldout（同牌不同 driver）+ 牌组级 heldout（hold out 1–2 副牌）；
  - per-cell Δ + CI 门（沿用你们的 17 格 / 24 格结构，非退化门 guard/meta/9180）；
- 3 seed（≥3 次独立训练）测方差；评估多 seed 只降测量噪声；
- 最终验证 = LB public episodes（live，无污染）。

### 2.7 改动 6：部署层（可选）—— Lethal proof search

- 你们已有 `cg.sim.lib` 的 `SearchBegin/SearchStep` 地基（`ptcg/rl/search_agent.py`）；
- 做一个 **AND-OR 证明搜索**：我方 OR / 随机·对手选择 AND；终止=拿完奖赏或清空对手；预算 1s/250k states/深度 96；找到 → 打证书第一步；找不到 → 策略；
- 不用 value 函数（value-guided search 已被证明降胜率）。

---

## 3. 如何达到“可预期的提升”：分阶段里程碑与门

### Stage 0 — 数据与算力盘点（本地，零 Engine）

- 统计可编出的帧数（按双视角 + 最终评分过滤）、牌组数、rating 可用性；
- 估算 3090 上 BC 每 epoch 时长；单卡 global batch 可行性；
- 门：数据量 ≥ 目标（例如 ≥ 百万级帧），否则先扩数据。

### Stage 1 — 表示层（DSL tokenizer + CardProgram 编码器）

- 解析覆盖率、节点/关系 schema 完备性、cache 大小/耗时；
- 单元测试（Slowking 复制招式、Cradily 抛硬币、Poltchageist 持续防护、Mist Energy 等）；
- 门：覆盖率 ≥ 99%（余下 fallback）。

### Stage 2 — 垂直切片（同数据、同尺子）

- 新架构 **4.5M / 16M** BC（+ 旧 4.55M 同数据基线）；
- 指标：held-out exact action accuracy + 17 格小规模面板（n=100/格量级）；
- 门：新架构 ≥ 旧基线（同数据同算力）；否则先查实现/数据。

### Stage 3 — 配方与消融（便宜、单卡）

- BC scaling：2M / 4.5M / 8M / 16M → 找饱和点；
- batch 扫描（梯度累积）+ LR 扫描（1e-5–1e-4 量级）；
- aux 头消融：λ_aux ∈ {0, 0.05, 0.1, 0.2}，detach vs joint，belief token 回喂；
- 门：每项都按“对局面板 / 校准 / 稳定性”判，无收益即关掉。

### Stage 4 — 专家联赛 + 蒸馏

- 16 个 archetype 专家（从 BC 初始化）→ 联赛 PPO → 蒸馏出 generalist（20M 起）；
- 锚定评估（每 100 update × 16 专家 × 100 局）+ 独立 heldout；
- 3 seed 验证方差。

### Stage 5 — 单牌组专精 + 独立评估 + live

- 选 1–2 副牌（如 Dragapult / Slowking 或本地主力 0904）→ generalist 初始化 → 对冻结专家 PPO；
- 独立评估（per-cell 门）→ 通过后替换 FX / 提交 → live 观察（Beldum-like 组等）；
- 停损：若 Stage 2/3 结论为“新架构 < 旧基线”、“aux 无益”等 → 回到最简配置或调整方向，不硬堆步数。

---

## 4. 风险与对策

| 风险 | 对策 |
|---|---|
| 数据量远小于 14th（14.1M 帧） | Stage 0 先盘点；不够就扩公开回放（双方视角、最终 rating ≥1050） |
| 单卡 batch 不够 → 方差大 | 梯度累积：512→1024→2048→4096 扫临界 batch；θ 配 LR |
| 多任务（策略/价值/aux）冲突 | λ 小网格 + detach 消融；aux 无收益就关 |
| BC 精度涨 ≠ 强度涨 | 唯一判据 = 17 格面板 + live；不看 loss/accuracy |
| 训练-评估污染（拿训练对手当评估） | heldout 换驾驶员 / 换牌组；锚定评估只当进度尺 |
| 评估噪声（洗牌未播种、n 小） | 预注册 n/CI；3 seed 训练；评估多 seed 只降测量噪声 |
| 约定外的复杂度（WAL/KL 门等） | 沿用已验证的预注册/预算纪律，不重造新机制 |
| 时间/预算 | 小步快跑：BC 阶段单卡小时级；PPO 预算按 physical starts 账本管理 |

---

## 5. 一句话总结

**骨架照 14th（BC → 专家联赛+蒸馏 → generalist → 单牌组专精 → 部署）；改动三处：①卡牌知识换结构化 DSL（规则语义保留）；②动作表示换每选项 token + 自回归多选；③加隐藏信息/对手意图的预测头（14th 也没有）。规模按单卡缩小（4.5M/16M BC 阶梯，20M+ generalist），每步用“同数据同尺子 + 独立 heldout + 预注册门”验证，达不到就停/换方向——这才是“可预期的提升”，而不是押注。**
 这个方案