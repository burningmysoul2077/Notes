# 五、General OPD 训练实战与对比分析

## 5.1 总体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          本地控制端 (Local Script)                          │
│  职责：流程编排、规则计算、数据组装                                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  [1. 数据准备] 加载 DeepMath prompt (无标准答案)                            │
│       │                                                                     │
│       ▼                                                                     │
│  [2. Student 采样] 请求云端 Student Sampler 生成 completion                 │
│       │ (返回: completion_ids, student_logprobs)                            │
│       ▼                                                                     │
│  [3. Teacher 批改] 请求云端 Teacher 对 (prompt + completion_ids) 打分       │
│       │ (返回: teacher_logprobs，截取 completion 部分)                      │
│       ▼                                                                     │
│  [4. 本地计算] advantage = -(student_logprobs - teacher_logprobs)           │
│       │                                                                     │
│  [5. 数据对齐] 构造 Datum: prompt 部分 advantage 强制填 0 (Observation Mask)│
│       │                                                                     │
│       ▼                                                                     │
│  [6. 云端更新] 发送 Datum 给 Training Client ➔ forward_backward + optim_step│
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
          │                                             │
          │ (RPC 调用)                                  │ (RPC 调用)
          ▼                                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          云端计算端 (PyTRIO Cloud)                          │
│  职责：提供算力，执行繁重的矩阵运算                                         │
├─────────────────────────────────────────────────────────────────────────────┤
│  [Student Sampler]      : 加载最新 LoRA，执行自回归生成 (Sampling)         │
│  [Teacher Evaluator]    : 冻结权重，执行前向传播计算指定序列的 Logprobs    │
│  [Training Engine]      : 执行 Importance Sampling Loss 计算与梯度反向传播 │
└─────────────────────────────────────────────────────────────────────────────┘
```





