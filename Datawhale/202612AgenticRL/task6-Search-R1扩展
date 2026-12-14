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

## 1.2
