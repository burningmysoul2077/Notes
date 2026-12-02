# Agentic RL Lab  Task01 快速入门指南



## 1. 安装核心工具链

### 1.1 核心工具链一览

> 本地依赖里的 `torch` 是 CPU 版，仅在编写自定义损失函数（如 `forward_backward_custom`）时才需要用到。内置 loss（如 `cross_entropy`, `ppo`）全程在云端计算，不消耗本地算力。

| 组件 | 运行位置 | 核心职责 |
| --- | --- | --- |
| **PyTRIO** (`pytrio==0.2.10`) | 云端 | 前向传播、反向传播、优化器更新、采样、权重保存 |
| **SwanLab** (`swanlab==0.10.4`) | 云端 + 本地日志 | 记录指标曲线、超参数、终端输出，方便实验对比与作业提交 |
| **本仓库代码** | 本地 | 提供数据集、Tokenizer、Reward 函数、训练循环，将上述两家服务串联起来 |

### 1.2 PyTRIO

> 远程后训练服务

- **定位**：本地脚本把数据和 loss 发过去，云端算梯度、更新权重、返回采样结果（思路接近 Tinker 的 Train API）。仓库里所有 RL 算法都跑在它上面。
- **注册与登录**：
  1. 打开官网 `pytrio.com` 用邮箱免费注册。
  2. 登录后进入控制台 `pytrio.com/dashboard`，复制 API Key。
  3. 终端执行 `uv run trio login`，粘贴 Key（不回显，属正常现象），看到 `Login successfully` 即可。
- **替代方案**：在 CI 或脚本等不方便交互的场景，可通过 `uv run trio login -k YOUR_API_KEY` 或直接设置环境变量 `PYTRIO_API_KEY` 实现无交互登录。
- **验证连接**：执行 `uv run python -c "import pytrio as trio; print(*trio.ServiceClient().get_supported_models(), sep='\n')"`，能打印出模型清单（如 `Qwen/Qwen3.5-4B`）即表示连通。

### 1.3 SwanLab

> 实验记录与可视化

- **定位**：负责记录 reward 和 loss 曲线、超参数等。国内服务，无需翻墙，是组队学习提交训练记录的核心工具。
- **注册与登录**：
  1. 在 `swanlab.cn` 注册账号。
  2. 登录后到个人设置页复制 API Key。
  3. 执行 `uv run swanlab login` 和 `uv run swanlab verify` 完成验证。
- **四种运行模式 (`mode`)**：
  1. `online`：本地 + 云端（默认，需要登录，**组队学习强烈推荐**，方便提交评审链接）。
  2. `local`：仅本地，使用 `swanlab watch` 查看。
  3. `offline`：仅本地，之后可通过 `swanlab sync` 补传。
  4. `disabled`：不记录，适用于纯跑训练、不看曲线的场景。

------

## 2. 环境准备与依赖管理

- **核心依赖**：Python >= 3.13 环境，强烈推荐使用 `uv` 进行包管理。
- **安装 uv**：
  ```bash
  # macOS / Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Windows (PowerShell)
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **克隆仓库并同步依赖**：
  ```bash
  git clone https://github.com/datawhalechina/agentic-rl-lab.git
  cd agentic-rl-lab
  uv sync
  ```
  *注：`uv sync` 会按 `uv.lock` 创建 `.venv` 并安装全部依赖。若本地 Python 低于 3.13，`uv` 会自动下载合适版本，无需手动干预。*
- **激活虚拟环境**：
  ```bash
  # macOS / Linux
  source .venv/bin/activate
  # Windows PowerShell
  .venv\Scripts\Activate.ps1
  ```
  *提示：仓库里的命令建议都加 `uv run` 前缀，或在激活虚拟环境后执行，否则会报 `command not found`。若 PowerShell 提示「禁止运行脚本」，可执行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。*
- **网络优化（可选）**：若下载缓慢，可配置镜像源：
  ```bash
  uv sync --default-index https://mirrors.cernet.edu.cn/pypi/web/simple
  # macOS / Linux
  export HF_ENDPOINT=https://hf-mirror.com 
  # Windows PowerShell: $env:HF_ENDPOINT = "https://hf-mirror.com"
  ```

---

## 3. 基础概念：读懂代码的最小词汇表

> 这里只讲到能读懂代码的程度，详细的数学推导和算法对比在各章正文中展开。

- **SFT 与 RL**：SFT（监督微调）给标准答案，模型按 `cross_entropy` 学习；RL（强化学习）让模型自己作答，用 reward 打分，把好的回答强化、差的压下去。后续章节多为 RL 或蒸馏，SFT 仅作为热启动出现。
- **Policy、Rollout、On-policy**：Policy 是当前正在训练的权重；从 prompt 出发生成一次回答叫一条 rollout。On-policy 指训练数据由当前权重采样而来，因此 demo 中每个 step 都是先存权重、再采样、最后更新。用旧权重采的数据是 off-policy，两者之间的偏差靠重要性比率补偿。
- **Reward**：给一条回答打的分数。例如 GSM8K 中是 0/1（boxed 答案是否匹配）。Reward 设计往往比算法本身更影响最终结果，各章 readme 都会单独解释。
- **Advantage 与组 (Group)**：GRPO 对同一道题采样 `group_size` 个回答，`advantage = reward - 组内平均 reward`。比平均好的被鼓励，比平均差的被压低。这省去了额外训练 Critic 模型的麻烦。若整组 reward 全相同，advantage 全为 0，即为日志中的退化组 (degenerate group)。
- **Old logprobs 与重要性比率**：Logprob 是每个 token 的对数概率。同一 token 在新旧 policy 下的概率之比即为重要性采样比率。RL loss 基本都在对这个比率乘 advantage 做文章（如 PPO 给比率加 clip，CISPO 换了 clip 的位置）。
- **LoRA 与权重**：Demo 中不动 base model，只训练一个低秩适配器（rank 32）。训练结束保存的即是这份适配器：`save_weights_for_sampler` 存给采样和评测用，`save_state` 存完整 checkpoint 用于续训。权重地址为 `trio://` 形式。
- **OPD (On-Policy Distillation)**：同样用 student 自己采样的回答，但信号不是 reward：teacher 模型对 student 的回答逐 token 算 logprobs，用 student 与 teacher 的差（reverse KL）当 advantage，相当于老师逐 token 批改。
- **多轮与 Observation Mask**：Agentic RL 让模型在回答中途调用工具（搜索、代码解释器、TextWorld 环境等）。工具返回的内容（observation）拼进上下文，但**不参与 loss 计算**——环境说的话不是模型的动作，不该被强化。代码中体现为这些 token 的 logprobs 和 advantages 填 0。



---

## 4. GRPO 快速启动

![imagetext](https://raw.githubusercontent.com/burningmysoul2077/Notes/44b7c03ae83a0167cbba01a2185ab56791f62d7f/ScreenShots/Datawhale%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/task1_1.png)
![imagetext](https://raw.githubusercontent.com/burningmysoul2077/Notes/44b7c03ae83a0167cbba01a2185ab56791f62d7f/ScreenShots/Datawhale%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/task1_2.png)
![imagetext](https://raw.githubusercontent.com/burningmysoul2077/Notes/44b7c03ae83a0167cbba01a2185ab56791f62d7f/ScreenShots/Datawhale%E7%BB%84%E9%98%9F%E5%AD%A6%E4%B9%A0/task1_3.png)


---

# 总结

- 本章是进入 Datawhale `agentic-rl-lab` 仓库的第一站：装好环境、注册账号、跑通第一次训练，并厘清后续章节所需的核心概念。
- **全程不需要本地 GPU**。训练和采样跑在 PyTRIO 的云端 GPU 上，本地电脑（一台能联网的笔记本即可）只负责数据处理、Reward 计算和训练循环控制。
- **跨平台支持**：命令默认按 macOS / Linux 的 bash 编写。Windows 用户推荐使用 Git Bash 直接照抄；若使用 PowerShell，环境变量、激活和续行的写法需做相应调整（文中已单独标注）。

