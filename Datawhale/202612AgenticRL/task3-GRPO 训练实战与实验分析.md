# 三、GRPO 训练实战与实验分析

## 1. 阅读GRPO代码

- [源码地址](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/03-grpo.py)

### 1.1 思维导图

```
#  GRPO (03-grpo.py) 核心架构思维导图

## 1. 宏观架构 (本地-云端协同)
├── 本地电脑: 数据准备、规则定义 reward、Advantage计算、流程控制
├── 云端 (PyTRIO): 模型加载、并发采样(Rollout)、梯度计算(Forward/Backward)、权重更新
└── 监控 (SwanLab): 实时记录 Reward, Loss, Degenerate Ratio 等指标

## 2. 核心模块拆解 (自上而下)
├── A. 配置与数据 (Config & Data)
│   ├── 超参数: batch_size, group_size, temperature (必须 >0 以保证多样性)
│   └── 数据集: GSM8K (数学推理，Sparse Reward 场景)
│
├── B. 规则定义 (Prompt & Reward)
│   ├── Prompt: Few-shot 示例 + 强制要求 \boxed{} 格式
│   └── Reward: 提取 \boxed{}，与标准答案完全匹配得 1，否则得 0
│
├── C. Rollout 采样 (run_rollout_group) 
│   ├── 动作: 对同一 prompt，同步采样 group_size 个 completion
│   ├── 记录: 保存生成的 tokens 和 旧策略的 logprobs
│   └── 难点: .result() 同步阻塞等待云端返回
│
├── D. Advantage 计算 (GRPO 灵魂) 
│   ├── 公式: Advantage = Reward - Mean(Reward_of_Group)
│   ├── 原理: 用组内均值替代 Value Model，降低方差，节省显存
│   └── 避坑: 检测 Degenerate Group (全0或全1)，直接 continue 跳过
│
├── E. 数据对齐 (build_grpo_datum) 
│   ├── 拼接: input = prompt + completion[:-1]
│   └── 核心难点 (Observation Mask): 将 prompt 部分的 advantage 强制填充为 0.0
│       └── 原因: 模型只应对自己生成的 action (completion) 负责，不对环境 observation (prompt) 负责
│
└── F. 模型更新 (Optimization) 
    ├── 流程: forward_backward (算梯度) ➔ optim_step (Adam更新)
    └── Loss 对比:
        ├── importance_sampling: -ratio * advantage (无保护，易崩溃)
        └── ppo: -min(ratio*adv, clip(ratio)*adv) (引入 Trust Region，更稳定)
```

### 1.2 总体架构


- 它的核心循环 training loop 可以概括为 5 个标准步骤：
1. 取题：从 `GSM8K` 数据集中抽取一个 Batch 的数学题。
2. 冻结与采样 `Rollout`：保存当前模型的 `LoRA` 权重，让云端模型针对每道题生成 group_size 个不同的回答，并记录生成时的概率 logprobs
3. 本地阅卷与算优势：本地代码提取 `\boxed{}` 答案进行打分 `Reward`，并计算 组内相对优势 `Advantage` = Reward - Mean Reward
4. 数据对齐  `Datum`：将 Prompt 和 Completion 拼接，并屏蔽 Prompt 部分的 Advantage，打包成云端能理解的格式。
5. 云端更新：将打包好的数据发给云端，计算 `Loss` 和梯度，更新模型权重。

- 按照代码从上到下的执行顺序，拆解为 **六** 个核心模块。

### 1.3 模块 1：配置与数据准备 config & setup
- 代码位置：GRPOConfig, parse_args, load_gsm8k_train
浅层理解：定义命令行参数（如 batch_size=4, group_size=8），并下载 GSM8K 数学题数据集。
深层原理：强化学习对超参数极其敏感。temperature 和 top_p 决定了模型采样的“创造力”。如果设为 0，模型每次输出都一样，group_size 就失去了意义（Advantage 全为 0）。必须保持一定的随机性（如 temperature=1.0），才能让模型探索出不同的解法。


### 1.4 模块 2：定规矩 prompt & reward
代码位置：FEWSHOT_PREFIX, extract_boxed, grade_answer
浅层理解：给模型一个示例（Few-shot），要求它把答案写在 \boxed{} 里。阅卷时，只提取最后一个 \boxed{} 的内容，和标准答案比对，对得 1 分，错得 0 分。
深层原理 (Sparse Reward)：数学推理是典型的稀疏奖励 (Sparse Reward) 任务。中间推理过程无论多精彩，只要最后答案错了，Reward 就是 0。这要求模型必须具备真正的逻辑推理能力，而不是靠“碰运气”拿步骤分。
