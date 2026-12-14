# 基于行为克隆的 MuJoCo 倒立摆控制

课程项目，任务是从接近直立的初始状态保持平衡，不是从下垂状态把杆摆起来。训练用脚本动作作为监督标签；仿真回报只用于评估，不是强化学习。目录不导入上层项目的代码。

## 1. 获取项目和报告权重

**整目录拷贝：**复制整个 `pendulum_bc_course`，包含 `mujoco_data/` 和 `vla-checkpoint/`。无需复制上层项目、旧 `.venv` 或 Hugging Face 缓存。

**从 GitHub 获取：**在仓库的 **Releases** 页面选择要复现的版本，获取该标签的源码，并从同一个 Release 的 **Assets** 下载 `vla_policy.pt`，放到项目根目录下的 `vla-checkpoint/vla_policy.pt`。自动生成的源码 ZIP 不包含这份权重。如果还没有可用的 Release 附件，请使用包含权重的本地副本，或跳过 BLIP。

如果只做无图像的三组对照，可以跳过权重下载，直接运行 `python reproduce.py --state-only`。

## 2. 安装环境

在项目目录运行。参考环境为 **macOS arm64、Python 3.13.15**；完整复现已在该环境实测，Windows/Linux 未做端到端验证。机器需要能安装 `requirements.txt` 中的固定版本。安装依赖通常需要联网；准备好数据与权重后，复现不需要访问 Hugging Face。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Windows PowerShell 可以不激活虚拟环境，直接使用其中的 Python：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Windows 上将下文命令里的 `python` 换成 `.\.venv\Scripts\python.exe`。若固定版本无法安装，先确认操作系统、CPU 架构和 Python 版本是否有对应安装包；换版本后得到的结果不视为已验证环境中的逐项复现。

## 3. 校验并运行

```bash
# 仅检查数据与权重，不训练、不启动 MuJoCo，也不需要第三方 Python 包
python reproduce.py --check-only

# 重训仅状态模型，使用附带 BLIP 权重，重跑报告中的 40 个闭环回合
python reproduce.py

# 同时按原配置重采数据、重导出演示 GIF，另存到新目录
python reproduce.py --collect --gifs --output-dir runs/reproduced_full

# 没有 OpenGL 时，复现不需要图像的三组对照
python reproduce.py --state-only --output-dir runs/reproduced_state_only
```

报告权重为 **904,530,128 字节（约 863 MiB）**，SHA-256 记录在 [`vla-checkpoint/SHA256SUMS`](vla-checkpoint/SHA256SUMS)。`--check-only` 以及完整复现都会自动计算并核对哈希；不匹配时请重新下载对应版本的附件。只想校验无 BLIP 模式的输入，可运行 `python reproduce.py --state-only --check-only`。

`reproduce.py` 使用空的 Hugging Face 缓存和离线模式，按固定轨迹划分训练，用种子 1000–1009 评估，最后逐回合对比报告结果并生成 `comparison.json` 和 `comparison.csv`。报告用的是随附的 3,228 条原始示范；另行采集的图片保留在新目录，不会替换报告数据。输出目录必须是新目录，可用 `--output-dir` 指定，默认 `runs/reproduced`。不同硬件或 OpenGL 实现可能造成数值或像素差异。

实测：从移到临时目录的独立副本运行 `--collect --gifs`，重采记录和 PNG 各有 3,228/3,228 项与随附数据一致，重训的仅状态模型训练日志一致，40/40 个闭环回合与报告一致，两段 GIF 也可以逐字节重现。BLIP 新训练路径已在空缓存下用小样本验证训练、保存和加载，不将其结果计入报告。

## 快速演示

已有 checkpoint 可以直接运行，不必再训练。建议先看 `results/state_demo.gif` 和 `results/blip_demo.gif`：同一种子 1000，画面均标注步数、动作和摆角。

```bash
python mujoco_vla_test.py eval --policy state --render --verbose
python mujoco_vla_test.py eval --policy blip --render --verbose
```

BLIP 即使不打开窗口也需要离屏 OpenGL；在 macOS 上建议从本机图形会话的终端运行。若环境不能创建 OpenGL 上下文，仍可用 `--state-only` 重训和评估前三组、播放随附的 GIF。

## 数据与训练

`mujoco_data/` 是原有数据的独立副本：20 条轨迹、3,228 个同步图像、状态与动作样本。状态为 `[小车位置, 摆杆角度, 小车速度, 摆杆角速度]`，动作是单步、单维的小车驱动控制量。文本指令固定为 `keep the pole upright`。

```bash
# 本次报告所用的仅状态模型：18 条训练轨迹、2 条验证轨迹
python train_state.py --epochs 40 --output-dir runs/state_retrain

# 离线复用本地的 BLIP 主干权重，重新初始化动作策略层
python VLA_train.py --epochs 1 --batch-size 4 --seed 42 --output-dir runs/blip
python mujoco_vla_test.py eval --policy blip --checkpoint runs/blip/best/vla_policy.pt

# 可用同一脚本生成新的示范，默认不覆盖现有数据
python mujoco_vla_test.py collect --output-dir new_data --episodes 20
```

`course_data.py` 按完整轨迹划分训练和验证集；不把相邻帧拆到两边。仅状态模型只使用训练集统计量做归一化。BLIP 默认从本目录的 checkpoint 读取预训练主干（已核对其 473 项张量与原始预训练版本完全相同），不会沿用旧动作头。新训练使用相同轨迹划分，分别保存 `best/` 和 `final/`，可通过 `reproduce.py --train-blip` 额外运行。报告评估使用随附的**历史 BLIP 权重**；新训练不会生成相同的历史动作头，它是可复现的新实验，不替代报告结果。

## 实测结果

| 方法 | 平均回报 | 标准差 | 达到 200 步且未失败 |
|---|---:|---:|---:|
| 零动作 | 23.5 | 3.32 | 0/10 |
| 脚本控制器 | 168.6 | 23.61 | 3/10 |
| 仅状态行为克隆 | 169.2 | 23.45 | 3/10 |
| 已有 BLIP 策略 | 25.7 | 4.45 | 0/10 |

逐回合记录在 `results/comparison.csv`，汇总在 `results/comparison.json`，训练损失和轨迹划分在 `runs/state/training.json`。只有 10 次回合，169.2 与 168.6 的小差距不代表有显著提升。现有实验也不是严格的图像消融：两种学习策略的架构及训练条件不同，不能把差异直接归因于图像。完整讨论在 `结课报告.docx`。
