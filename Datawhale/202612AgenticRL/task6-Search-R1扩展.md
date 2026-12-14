# 六、 Search-R1

> `train.py`是一个典型的 基于组相对策略优化（GRPO, Group Relative Policy Optimization）范式的 Agent 强化学习训练脚本。它的核心目标是训练模型（如 Qwen3.5-4B）学会在回答问题时，自主决定何时调用搜索工具、如何解析搜索结果，并最终给出正确答案。

## 1.1  思维导图

```
Search-R1 训练脚本 (train.py)
│
├── 1. 参数配置 (parse_args)
│   ├── 模型与训练: base-model, lora-rank, learning-rate, max-steps
│   ├── 采样与搜索: group-size, questions-per-batch, search-backend, max-search-calls
│   ├── 长度控制: max-trajectory-tokens, max-assistant-tokens, max-train-context-tokens
│   └── 日志与保存: run-name, swanlab-mode, save-every
│
├── 2. 环境初始化 (main 函数开头)
│   ├── 搜索客户端: create_search_client (DeepSeek 或 Wikipedia)
│   ├── 数据准备: shuffled_examples (打乱并截取训练集)
│   ├── 训练客户端: create_lora_training_client (初始化 LoRA 或恢复 State)
│   └── 实验跟踪: swanlab.init (记录超参数)
│
├── 3. 核心训练循环 (Training Loop: for step in max_steps)
│   ├── Step 3.1: 获取当前 Batch 的问题 (take_batch)
│   ├── Step 3.2: 导出当前权重用于采样 (save_weights_and_get_sampling_client)
│   ├── Step 3.3: Rollout 采样 (rollout_batch) -> 生成多条带搜索的 Trajectory
│   ├── Step 3.4: 构建训练 Datum (build_datum) -> 轨迹展平、右移对齐、分配 Advantage
│   ├── Step 3.5: 策略更新 (forward_backward + optim_step) -> 若 advantage 不全为 0 则更新
│   ├── Step 3.6: 指标汇总 (rollout_metrics + search_client.stats)
│   └── Step 3.7: 日志记录与 Checkpoint 保存 (swanlab.log + save_checkpoint)
│
└── 4. 关键辅助模块 (Helper Functions)
    ├── build_datum: 核心算法！处理多轮对话的 Token 右移对齐与 Advantage 掩码
    ├── rollout_metrics: 计算 Reward、准确率、工具调用率等评估指标
    ├── degenerate_group_count: 统计“退化组”（整组 advantage 均为 0 的问题）
    └── save_checkpoint: 同时保存训练状态(state)和推理权重(weights)
```




------

## 1.2 训练源码分析

### 1.2.1 总体架构：GRPO 风格的 Agent 训练

- 传统的 RLHF (如 PPO) 需要一个独立的 Critic 模型来估计价值，计算成本高。而本脚本采用的是 GRPO (Group Relative Policy Optimization) 思想：
1. 对于同一个问题，采样 group_size（例如 8 条）不同的回答轨迹（Trajectory）。
2. 计算这 8 条轨迹的 Reward（奖励），然后计算组内相对 Advantage（优势）。
3. 如果某条轨迹的 Reward 高于组内平均，它的 Advantage 为正，模型会被鼓励生成类似序列；反之则被惩罚。

- 整个过程不需要 Critic 模型，大幅节省显存。

### 1.2.2 核心模块拆解

#### 模块 A：交互与采样 (rollout_batch)

- 模型不是直接生成最终答案，而是生成包含 `<tool_call>` 的中间步骤。脚本会拦截这些调用，通过 `search_client` 获取真实搜索结果，再将结果作为 `observation` 喂回模型，形成多轮交替的 `Trajectory`（轨迹）。

#### 模块 B：数据对齐 (build_datum)

- 这是源码中最精妙的部分。大语言模型的训练是“预测下一个 token”。该函数将多轮的 [Observation, Completion, Observation, Completion] 展平为一个长序列，并右移一位作为 Target。同时，它巧妙地为 Observation（环境/工具返回的内容）分配 advantage = 0.0（因为模型不需要为环境的输出负责），只为 Completion（模型生成的部分）分配计算好的组内 Advantage。

#### 模块 C：训练与优化 (forward_backward & optim_step)

- 使用 PyTRIO 框架提供的接口，将构建好的 Datum 送入模型。框架内部会自动处理 Importance Sampling（重要性采样）损失计算，并执行 Adam 优化器步进。

#### 模块 D：工程与监控 (SwanLab & Checkpoint)
- 记录详细的指标（如工具调用成功率、平均 Reward、耗时），并定期保存两套文件：state（包含优化器状态，用于断点续训）和 weights（仅包含模型权重，用于后续推理采样）。

![imagetext](https://raw.githubusercontent.com/burningmysoul2077/Notes/44b7c03ae83a0167cbba01a2185ab56791f62d7f/ScreenShots/Datawhale%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/20261214-agentic-rl-task6_1.png)

-----

## 1.3 评测 Base Model

### 1.3.1 执行的命令

```
uv run python experiments/search-r1/eval.py \
    --batch-size 16 \                      # 每次并发处理 16 个问题，加速评测
    --base-model Qwen/Qwen3.5-4B \         # 使用未经 RL 微调的原始基座模型
    --search-backend deepseek \            # 使用 DeepSeek 官方搜索 API 作为外部工具
    --search-count 3 \                     # 每次搜索请求返回 Top 3 个网页片段
    --search-concurrency 16 \              # 允许最多 16 个并发搜索请求（与 batch-size 匹配）
    --search-timeout 60 \                  # 单次搜索超时时间设为 60 秒
    --output experiments/.../eval_results_base_deepseek_api.jsonl # 保存详细预测结果的文件路径
```
![imagetext](https://raw.githubusercontent.com/burningmysoul2077/Notes/44b7c03ae83a0167cbba01a2185ab56791f62d7f/ScreenShots/Datawhale%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/20261214-agentic-rl-task6_2.png)

------

## 1.4 评测 RL后的Model

> 核心目的：验证经过 GRPO 强化学习微调后，模型在 Agent 搜索问答任务上的能力是否超越了未训练的基座模型（Baseline）。

### 1.4.1 执行的命令

```
uv run python experiments/search-r1/eval.py \
    --batch-size 16 \
    --model-path 'trio://run_3uekfc9ulcwd/sampler_weights/search-r1-qwen35-4b-deepseek-final-weights' \  # 核心变化：使用了 RL 训练后的最终权重
    --search-backend deepseek \
    # ... 其他参数与 baseline 评测保持一致，确保公平对比
```


![imagetext](https://raw.githubusercontent.com/burningmysoul2077/Notes/44b7c03ae83a0167cbba01a2185ab56791f62d7f/ScreenShots/Datawhale%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/20261214-agentic-rl-task6_1.png)


### 1.4.2 发现了什么


### 1.4.3 得出什么结论

1. RL 成功激活了“检索增强”能力：
- Base 模型虽然也会调用搜索，但它往往“视而不见”或无法将搜索结果与问题对齐（导致 EM 只有 32.8%）。RL 训练通过 Reward 信号（答对给正反馈，答错给负反馈），强行让模型学会了 “阅读搜索结果 -> 提取关键信息 -> 生成正确答案” 的完整链路。
2. 没有陷入“过度思考/过度搜索”的陷阱：
- 在一些失败的 RL 训练中，模型会发现“只要我不断调用搜索，总有一次能蒙对”，导致 search_calls 飙升到 4 或 5，不仅浪费 API 成本，还会增加延迟。而你的模型 search_calls 稳定在 1.8 左右，说明它学会了精准检索，只在必要时搜索，这是非常高质量的策略收敛表现。
3. 格式约束被内化：
- format/rate 达到 94.2%，说明在训练过程中，格式错误的惩罚（Advantage 为负）起到了很好的作用。模型现在已经将“必须按特定格式输出”内化为生成策略的一部分。
