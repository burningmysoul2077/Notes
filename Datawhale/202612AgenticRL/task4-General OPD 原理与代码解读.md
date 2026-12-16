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

