## 57. D1 预注册：#4 score-blind 消融，两臂同在 `t_nf = 0.60`（2026-11-28，**在任何一次 LLM 调用之前写入并提交**）

**本条在第一次 LLM 调用之前提交。** 这是使"两臂表现相当"这一结果可发表、而不是沦为事后撤回的
唯一前提。两种读法都在下方预先写明，结果出来后不得改写本条，只能在新条目里引用它。

### 57.1 条件

- `t_nf = **0.60**`，`t_hem = t_sol = **0.5**`，**per-property 约定**（移动一个边界，另外两个保持 0.5）。
- 起点集：同一份 `data/starts_v1_73.json`，sha256
  `a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039`，用于配对。
- **必须显式记录：该起点集是按"在 0.5 下不可行"挑选出来的**，
  选择规则为文件内 `selection_rule = "not experiments.harness.scoring.is_feasible(p_sol, p_nf, p_hem)"`，
  在 0.5/0.5/0.5 下 **73 / 73 全部不可行**（`n_feasible_at_start = 227` 指的是被排除的池内其余成员）。
  失败模式分布：nonfouling 57、nonfouling+hemolysis 3、hemolysis 6、solubility 4、solubility+nonfouling 3。
  因此本轮报出的任何比率**不能读作"所有肽在 0.60 下都失败"**——它们是"一组按 0.5 失败挑出的肽在 0.60 下的表现"。
  在 0.60 下，73 个起点中 `nf >= 0.60` 的有 **8** 个（`nf >= 0.50` 的有 10 个），其余仍需提升 nf。
- 臂、controller、种子与预算，按 D0 已批准的形状：

| | 数量 |
|---|---|
| 臂 | 2（scored、score-blind） |
| controller | 2（gpt-6-luna、claude-sonnet-5-5） |
| 每臂每 controller 种子 | 3 |
| 总 run | **12** |
| 共同前瞻上限 | **k = 5**（`FeedbackPolicy.max_evaluations = 5`） |
| 随机提议地板 | 10 种子，predictor-only，**免费** |

**未削减为单 controller。** D0 允许在需要砍预算时减到一个 controller，但那会损失跨厂商复现；
本轮按两 controller 全量执行，未作该削减。

### 57.2 单一差异的具体界定（D2），含一处残余泄漏的事先声明

score-blind 臂与 scored 臂**只差一件事：controller 看不到预测器的数值输出**。
`experiments/feedback_refine/optimizer.py` 的提示词中共有五处由分数派生的内容，处理如下：

| 提示词字段 | score-blind 臂的处理 | 理由 |
|---|---|---|
| `Current scores: {...}` | **删除** | 预测器数值输出本身 |
| `history[].scores`、`history[].delta` | **删除** | 即"演化中的多属性状态"，是被消融的对象 |
| `history[].reason`（`target_improved` / `target_not_improved` / `previously_passing_property_failed`） | **压成 accept / reject 两值** | 原字符串以文字形式泄漏变化方向，正是 D2 点名的"nonfouling improved but still below target"一类 |
| `Thresholds: sol >= …; nf >= 0.60; hem <= …` | **保留** | 任务定义，不是预测器输出；两臂相同，且不含任何与具体序列相关的信息 |
| `Target: <property>` | **保留**（决策，见下） | — |

`history` 在 blind 臂里保留 `candidate`、`edit`、`accepted` 三项：
前两项是"不得重复提议已评估序列"这条指令所必需的，第三项即 accept/reject。

**`Target:` 保留，是一处预先声明的残余泄漏。** `choose_target` 由预测器数值选出"亏空最大的失败属性"，
故该行是预测器状态的一个**类别型读出**，严格按 D2"no direction-of-change language"可以主张删除。
本轮**决定保留**（用户决定，2026-11-28），理由与代价一并记录：

- 保留的理由：被消融的命题是"refinement 由演化中的多属性**状态**（数值及其轨迹）引导"，
  而 `Target:` 是一个几乎不演化的单一类别；删除它会同时移除任务指引，
  那样 blind 臂变差可能只反映"不知道该改哪个属性"，而非"看不到数值"，
  即引入第二个差异，正是 D0/A1 所反对的多重差异缺陷。
- 代价，必须在正文里写明：**本消融的盲化是不完全的**。审稿人可以主张 `Target:` 仍是预测器状态的读出。
  因此 blind 臂的结果只能表述为"在仍被告知目标属性的条件下，移除数值状态后的表现"。
- **该选择在看到任何结果之前固定。** 若结果出来后有人希望改用"连 `Target:` 一并删除"的版本，
  那是一次**新的、需要重新预注册的**实验，不得替换本条。

其余保持同一：同一循环 `FeedbackRefinement._feedback_proposal`、同一 `k = 5`、同一 parser、
同一重试策略（`max_proposal_attempts = 3`）、每个 controller 同一 provider 配置。
**接受规则完全不变且仍然使用预测器**：harness 照旧计算可行性与对目标属性的非回退，
`accept_candidate` 原样不改，只是 controller 不被告知数值。
提示词除上述字段外不作任何改动，**不借机改进提示词**。

### 57.3 假设与**两种读法，均事先写明**

待检验的命题是摘要中那句：refinement 由演化中的多属性状态引导，而非仅由语言推理引导。

- **若 score-blind 臂明显差于 scored 臂** → 该命题**得到支持**。
- **若两臂表现相当** → 该命题**不被支持**，摘要那句话必须改写。

**现有间接证据指向后者**，这一点同样事先写明，以免事后被当作意外：
跨模型一致性在"切哪里、去掉什么"上为 67–82%，但在"引入什么"上只有 25–30%；
Sonnet 每次调用只用 3–5 个隐藏推理 token（luna 约 300），却仍在每个种子上做完 73/73。
两者都更符合"调用了一个已有的先验"而非"在推理时真的用了预测器状态"。

**无论哪种结果都会如实报出。** 本条预注册正是让第二种结果成为可发表的结论、
而不是一次撤回的依据。

### 57.4 记录与计数口径

- 每个 run 记录 `git_sha`、`method_source_sha256`、以及**每次调用实际被服务的 model id**；
  manifest 中注明 `method_source_sha256` **只覆盖 `optimizer.py`**（§54.1 / A5），
  不覆盖 `agent.py`，而两臂的 provider 差异恰在 `agent.py`。
- 预算两根轴都报：LLM 调用数与 predictor forward 数；parse 重试**单独计数**，不混入搜索调用。
- `k_i` 为该肽实际评估过的不同候选序列数（不含起点）；被拒候选计入，重复提议已评估序列不计入。
- 共同前瞻上限，各臂各自提前成功即停，事后报告实际花费；
  **不得**事后按另一臂的停止时间或均值预算做匹配。
- 每个 run 独立缓存，key 含 checkpoint hash（`released-<task>:<sha16>`）；**不预热缓存**。
- **Claude 臂调用计数基线取 347，不取 345**：manifest 为 118 / 114 / 115（§54.3）；
  矩阵 caveat 段写的 345 是错的，本轮一律以 347 为基线。

### 57.5 D3 免费地板的事先判据（闸门）

随机提议臂在 `t_nf = 0.60`、10 种子、同一 73 起点、predictor-only、无 LLM 调用。
**per-start 闭式预测 `rand@5 = 29.42`**（已从已入库的
`results/derived/sweep_c3_results.json` 的 N 扫描 0.60 档复核：
`rand5_sub = 29.419527368398544`，`sub_pooled_rate = 0.1066451687204883`，
`sub_per_start_mean = 0.11979791217354303`）。
参照：0.5 档为 pooled 50.2 预测 / 49.9 实测、per-start 形式 46.19
（本次复核 `rand5_sub` 在 0.5 为 46.1931281866194）。
同时记录 0.60 的天花板：`ceiling_d1_sub = 61`（61 of 73）、`N_both_empty = 8`，二者均与文档一致。

**判据：预测与实测若出现实质偏离，立刻停下并报告，不继续跑 12 个 run。**
理由与 0.5 档相同：该一致性正是对 harness、阈值与起点集三者的联合校验，
0.60 上的偏离说明新条件本身有问题，而不是臂之间有差异。

**边界相等的处理路径从未被走过，0.60 上同样如此。** 沿用与 0.5 相同的包含约定
（`nf >= t_nf`、`sol >= t_sol`、`hem <= t_hem`），在 19,236 行枚举上普查：
`nf` 恰等于 0.60 的 **0 行**，`sol` 恰等于 0.50 的 **0 行**，`hem` 恰等于 0.50 的 **0 行**，
`m(t_nf=0.60)` 恰等于 0 的 **0 行**。
故 0.60 下的结论同样不依赖 inclusive / strict 之分（0.5 档的同一普查亦为零，§56.2）。
