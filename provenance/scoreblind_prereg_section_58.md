## 58. D1 预注册补充：盲化臂可见字段穷举清单、三种读法、以及覆盖重试路径的泄漏检查（2026-11-28，**仍在任何一次 LLM 调用之前**）

§57 已提交，但只写了"移除了什么"和两种读法。本条补足两段，并把泄漏检查从主模板扩大到
system prompt 与重试／修复路径。**§57 不改写**，本条与之合并构成完整的 D1 预注册。
本条同样在第一次 LLM 调用之前提交。

### 58.1 盲化臂**可见**字段穷举清单（正向列举，不是只列移除项）

score-blind 臂的 controller 在每次 `llm_mutate` 调用中**看得到的全部内容**，逐项穷举如下。
清单之外不存在第二个发往模型的字段。

| # | 可见内容 | 是否由预测器派生 | 说明 |
|---|---|---|---|
| 1 | 任务说明段（"You are a peptide refinement proposer. Propose exactly one substitution…"） | 否 | 两臂逐字相同，不改写 |
| 2 | 方向性通则（"Hemolysis must decrease; solubility and nonfouling must increase"） | 否 | 属性的定义方向，与具体序列无关；两臂相同 |
| 3 | `Current sequence: <seq>` | 否 | 当前父序列本身 |
| 4 | `Thresholds: solubility >= …; nonfouling >= 0.60; hemolysis <= …` | 否 | 任务定义；两臂相同；不含任何与该序列相关的信息 |
| 5 | `Target: <property>` | **是（类别型）** | **预先声明的残余泄漏**，见 §57.2 |
| 6 | `history[].candidate` | 否 | "不得重复提议已评估序列"所必需 |
| 7 | `history[].edit` | 否 | 同上；是已做过的编辑，不是其后果 |
| 8 | `history[].accepted` → **裸 accept / reject** | **是（二值）** | 消融后允许保留的唯一反馈，D2 原文"carries accept or reject and nothing else" |
| 9 | `retry_notes[].attempt` | 否 | 轮内第几次尝试 |
| 10 | `retry_notes[].reason` ∈ {`invalid`, `revisited`} | 否 | 结构性原因，非预测器派生 |
| 11 | `retry_notes[].detail`（解析／编辑校验的异常字符串） | 否 | 见 §58.3 的穷举核对 |
| 12 | `retry_notes[].sequence`（被判为重复的序列） | 否 | 仅在 `revisited` 时出现 |
| 13 | 输出格式约束（残基表、零起始位置、JSON 模板） | 否 | 两臂相同 |

**明确不可见**（scored 臂可见、blind 臂移除）：
`Current scores` 整行；`history[].scores`；`history[].delta`；
`history[].reason` 的原始字符串（`target_improved` / `target_not_improved` /
`previously_passing_property_failed`）——该字段被折成第 8 项的裸二值。

**不存在 system prompt。** 已核对：`agent.py::_complete` 将 `messages` 原样下传，
不注入任何 system turn；`AnthropicProvider` 虽实现了 system turn 的上提逻辑，但其注释
（`agent.py:502`）明确记录"no call site in the repo sends a system turn"，该路径未被使用。
两个 provider 均如此。

**本方法只有一个 LLM 调用点。** 已在既有六个 run 的 `agent_events.jsonl` 上实测：
`call_site` 只出现 `llm_mutate` 一种（luna s0 = 96、claude s0 = 118，与各自 `llm_calls` 相等）。
因此 `agent.py::_choose_target`（第 1127–1131 行，其提示词**带有完整数值分数**
"Scores: solubility 0.9161 (want >= 0.5000)…"）与基于 prompt 的 acceptance
**在本方法中从未被调用**：`FeedbackRefinement.run` 用的是 `optimizer.py` 模块级的确定性
`choose_target`，以及确定性的 `accept_candidate`。
**附带记录一处既有不一致（只记录，不修改）**：agent 配置里的
`target_selection = "llm"` 与 `acceptance = "prompt"` 两个轴**未被 `FeedbackRefinement` 遵循**，
该方法把二者硬编码为确定性实现。这不影响本消融（反而消除了一个泄漏点），
但配置所声明的与实际运行的不一致，应在 Methods 中按实际行为描述。

### 58.2 三种读法，**全部预先写明**

待检验的是摘要那句：refinement 由演化中的多属性状态引导，而非仅由语言推理引导。

- **读法一 —— scored 显著优于 score-blind。**
  数值 profile 确实在做事，**摘要那句按原样成立**。

- **读法二 —— 两臂相当。**
  结论是：**在已经知道哪个约束未被满足之后，数值的大小不再提供额外信息。**
  摘要须改写为：refinement 由**当前未被满足的约束**引导，而不是由 the evolving
  multi-property state 引导。
  **必须同时写明的限定**：因为本轮保留了 `Target:` 行，盲化臂仍以**类别形式**收到预测器状态，
  所以读法二**不是**"纯语言推理即足够"的结论，不得被表述成那样。
  它只支持"数值的量级是多余的"，不支持"预测器状态是多余的"。

- **读法三 —— score-blind 优于 scored。**
  结论是：**数值在主动误导 controller**（例如模型对概率量级作出错误的校准假设，
  因而偏离了仅凭目标属性就能做对的编辑）。
  先验上不太可能，但**预先写入**，以免真的出现时被当作噪声、被重跑掉或被重新解释。
  若出现，按原样报告，并把它作为"预测器输出不应直接喂给语言控制器"的证据，
  而不是当作实现缺陷去修。

三种读法在看到任何结果之前固定。**无论落在哪一种都如实报告。**

### 58.3 泄漏检查覆盖重试／修复路径（D2），逐项核对

重试路径上出现任何分数、方向或"接近边界"措辞，**整个消融作废**，故此处逐项核对而非断言。

`retry_notes` 的 `detail` 字段是异常字符串，其全部来源已穷举：
`json.JSONDecodeError` 的解析错误文本；`optimizer.py` 自身的
`"expected a substitution object"`、`"proposal must change exactly one residue"`；
以及 `tools/mutation.py` 的校验错误。后者的全部 `raise ValueError(...)` 文本已逐条检查
（`sequence must be a string`、`sequence is empty`、`position is required (0-indexed)`、
`position must be an integer, got …`、`substitute requires amino_acid`、
`operation must be a string`、`cannot delete from a sequence of length 1`、
`no substitution found`、`Invalid sequence.` 等）。
**全部为结构性／语法性校验信息，无一包含预测器分数、变化方向或边界距离措辞。**
结论：重试路径**不泄漏**，消融成立。
该结论在实现 score-blind 之后必须按实际生成的 blind 提示词**再核对一次**，
不得仅凭本条。

### 58.4 附带计数（只计数，不改行为）

按要求，在 `history` 中统计**非预测器派生的拒绝**条数，即拒绝原因属于
解析失败 / 位置非法 / 非标准残基一类（结构性），而非
`target_not_improved` / `previously_passing_property_failed`（预测器派生）。
该计数两臂都记，用于说明 blind 臂的 reject 里有多少根本与分数无关。
**它只是一个被记录的计数，不改变任何接受或停止行为。**

---
