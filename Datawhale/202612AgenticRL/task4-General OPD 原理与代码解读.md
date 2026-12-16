# General OPD 原理与代码分析

## 1.1 思维导图

```
General OPD (On-policy Distillation)
│
├── 1. 核心理念
│   ├── 痛点：传统离线蒸馏/SFT 存在训练与推理的分布偏移 (Distribution Shift)
│   ├── 解法：让学生在自己生成的序列上接受老师的反馈 (GKD + MiniLLM Reverse KL)
│   └── 核心公式：Advantage = -β * (student_logprob - teacher_logprob)
│
├── 2. 工具与生态
│   ├── PyTRIO：提供 sample() 和 compute_logprobs()，免部署远程训练/推理
│   ├── SwanLab：实验指标与训练过程可视化记录
│   └── 数据集：DeepMath-103K (Prompt-only，无需标准答案)
│
├── 3. 核心训练流程 (8步闭环)
│   ├── ① 准备 Prompt：加载并打乱数据，应用 Chat Template
│   ├── ② 初始化客户端：Student (LoRA 训练) + Teacher (冻结推理)
│   ├── ③ 刷新 Sampler：从当前 Student 导出采样器，保证严格 On-policy
│   ├── ④ Student 采样：生成 completion 并记录 old logprobs
│   ├── ⑤ Teacher 打分：对 prompt + student_completion 计算逐 token logprob (不重新生成！)
│   ├── ⑥ 构造 Datum：右移对齐，Prompt 区 advantage=0，Completion 区填入 reverse KL advantage
│   ├── ⑦ 策略更新：forward_backward (importance_sampling) + optim_step
│   └── ⑧ 监控与保存：记录 KL/吞吐指标，保存 sampler 权重
│
├── 4. 关键约束与工程实践
│   ├── 生死线：Student 与 Teacher 必须共享兼容的 Tokenizer
│   ├── 调参直觉：KL penalty 过大导致不稳定，过小则收敛慢
│   └── 评估陷阱：Reverse KL 下降 ≠ 任务准确率上升，需结合独立评测
│
└── 5. 扩展性
    ├── 替换数据集：数学、代码、多轮对话、Agent 轨迹均可
    ├── 替换 Teacher：更大参数模型、领域 SFT/RL 模型、专家 LoRA
    └── 性能优化：从同步版 (01-demo-sync) 平滑切换至异步并发版 (02-demo-async)
```

# 📝 Agentic RL 学习笔记：General OPD (在线策略蒸馏)

## 一、 思维导图 (Mind Map)

```text
General OPD (On-policy Distillation)
│
├── 1. 核心理念
│   ├── 痛点：传统离线蒸馏/SFT 存在训练与推理的分布偏移 (Distribution Shift)
│   ├── 解法：让学生在自己生成的序列上接受老师的反馈 (GKD + MiniLLM Reverse KL)
│   └── 核心公式：Advantage = -β * (student_logprob - teacher_logprob)
│
├── 2. 工具与生态
│   ├── PyTRIO：提供 sample() 和 compute_logprobs()，免部署远程训练/推理
│   ├── SwanLab：实验指标与训练过程可视化记录
│   └── 数据集：DeepMath-103K (Prompt-only，无需标准答案)
│
├── 3. 核心训练流程 (8步闭环)
│   ├── ① 准备 Prompt：加载并打乱数据，应用 Chat Template
│   ├── ② 初始化客户端：Student (LoRA 训练) + Teacher (冻结推理)
│   ├── ③ 刷新 Sampler：从当前 Student 导出采样器，保证严格 On-policy
│   ├── ④ Student 采样：生成 completion 并记录 old logprobs
│   ├── ⑤ Teacher 打分：对 prompt + student_completion 计算逐 token logprob (不重新生成！)
│   ├── ⑥ 构造 Datum：右移对齐，Prompt 区 advantage=0，Completion 区填入 reverse KL advantage
│   ├── ⑦ 策略更新：forward_backward (importance_sampling) + optim_step
│   └── ⑧ 监控与保存：记录 KL/吞吐指标，保存 sampler 权重
│
├── 4. 关键约束与工程实践
│   ├── 生死线：Student 与 Teacher 必须共享兼容的 Tokenizer
│   ├── 调参直觉：KL penalty 过大导致不稳定，过小则收敛慢
│   └── 评估陷阱：Reverse KL 下降 ≠ 任务准确率上升，需结合独立评测
│
└── 5. 扩展性
    ├── 替换数据集：数学、代码、多轮对话、Agent 轨迹均可
    ├── 替换 Teacher：更大参数模型、领域 SFT/RL 模型、专家 LoRA
    └── 性能优化：从同步版 (01-demo-sync) 平滑切换至异步并发版 (02-demo-async)
```

------

## 1.2 总体架构：什么是 General OPD？

>  **On-policy Distillation (OPD，在线策略蒸馏)** 是一种专为 **自回归生成模型** 设计的知识蒸馏范式。

- 它结合了 `GKD` (让学生在自己生成的序列上学习) 和 `MiniLLM` (使用 Reverse KL 散度作为优化目标) 的核心思想。

### 1.2.1 解决的痛点：分布偏移 (Distribution Shift)

- 传统的离线蒸馏或 SFT，是让学生背诵老师提前写好的“完美答案”。
- 但在实际推理时，学生模型一旦在某一步生成了与训练数据不同的 token，后续状态就会偏离训练分布，导致错误累积。
- **OPD 的解法**：让学生先“暴露”自己当前最可能犯的错误（On-policy 采样），然后老师沿着这条**真实发生的错误路径**，逐 token 地给出纠正信号。

### 1.2.3 核心数学直觉：Reverse KL

- OPD 的目标是最小化 Student 策略 $\pi_\theta$ 到 Teacher 策略 $\pi_T$ 的 Reverse KL 散度：
$$ D_{KL}(\pi_\theta \parallel \pi_T) = \mathbb{E}_{y \sim \pi_\theta}[ \log \pi_\theta(y|x) - \log \pi_T(y|x) ] $$

- 在 token 级别，第 $t$ 个 token 的优势 (Advantage) 被定义为：
$$ A_t = -\beta \cdot (\log \pi_\theta(y_t|x, y_{<t}) - \log \pi_T(y_t|x, y_{<t})) $$

- **直觉**：如果 Student 给某个 token 的概率 **高于** Teacher ($student\_logprob > teacher\_logprob$)，
    - 说明 Student “过度自信”地生成了老师不喜欢的词，此时 $A_t < 0$，训练会**压低**该 token 的概率。反之则提高。

------

## 1.3 各个模块分析 (基于 `01-demo-sync.py`)

- 代码将复杂的 OPD 流程封装为清晰的 8 个步骤，核心依赖于 PyTRIO 的底层能力。

### 1.3.1 模块 1：数据与客户端初始化
- **数据**：加载 `DeepMath-103K`，只需 `question` 字段渲染为 Prompt，**不需要标准答案**。因为监督信号完全来自 Teacher 的 logprob。
- **客户端**：
  - `training_client`：持有 Student 的可训练 LoRA，负责梯度更新。
  - `teacher_client`：完全冻结，仅用于调用 `compute_logprobs()`。

### 1.3.2 模块 2：On-policy 采样与 Teacher 打分 (核心亮点)
```python
# Student 采样并保存自己的 logprob
result = student_sampler.sample(prompt=..., return_text=False).result()
student_lps = result.sequences[0].logprobs 

# Teacher 对【完全相同】的 token 序列打分 (绝不重新生成！)
all_ids = prompt_ids + completion_ids
teacher_lps = teacher_client.compute_logprobs(trio.ModelInput.from_ints(all_ids)).result()[len(prompt_ids):]
```
**精妙之处**：`compute_logprobs` 允许 Teacher 直接接收已有的 token ID 序列并返回对应的概率，避免了 Teacher 重新生成导致的 token 无法对齐的问题。这是实现逐 token 级 Reverse KL 计算的工程基石。

### 1.3.3 模块 3：构造右移对齐的 Datum
自回归模型通过当前位置预测下一个 token，因此必须右移对齐：
```python
input_ids = prompt_ids + completion_ids[:-1]
target_ids = [0] * prompt_loss_len + completion_ids
padded_advantages = [0.0] * prompt_loss_len + list(advantages) # Prompt 区 advantage 强制为 0
```
**精妙之处**：Prompt 部分的 `advantage` 和 `logprob` 被填充为 `0.0`。这确保了模型**只针对自己生成的 Completion 部分**计算损失和更新梯度，而不会去“学习”如何生成用户的 Prompt。

### 1.3.4 模块 4：策略更新与重要性采样
```python
fwd_bwd = training_client.forward_backward(datums, loss_fn="importance_sampling")
```
由于计算 Advantage 时使用的是采样时的 `old student logprob`，而在 `forward_backward` 时 Student 的参数可能已发生微小变化，`importance_sampling` 损失函数会自动使用新旧策略的概率比 (Ratio) 来修正梯度，保证更新的无偏性。

---

## 1.4 深度对比：OPD vs SFT vs 离线蒸馏

| 对比维度 | 传统离线蒸馏 (Offline Distillation) | 监督微调 (SFT) | 在线策略蒸馏 (OPD) |
| :--- | :--- | :--- | :--- |
| **训练 Completion 来源** | 固定数据集或 Teacher 预先生成 | 固定高质量标注数据 | **当前 Student 实时采样 (On-policy)** |
| **Teacher 的角色** | 提前生成目标答案或 Soft Target | 无 (依赖人工标注) | **实时对 Student 的实际轨迹计算逐 token logprob** |
| **学习目标** | 模仿静态数据分布 | 拟合标准答案的 Next Token | **最小化 Student 到 Teacher 的 Reverse KL** |
| **分布偏移问题** | 严重 (训练时看完美答案，推理时自己乱生成) | 中等 (暴露强制 (Exposure) Bias) | **极小 (在自身生成的错误路径上被纠正)** |
| **计算成本** | 低 (可离线准备) | 低 | **高 (每步需 Student 采样 + Teacher 打分)** |




