# MuJoCo 倒立摆行为克隆与视觉消融（v2）

在原版 Gymnasium `InvertedPendulum-v5` 中保持摆杆直立。先用 LQR 生成示范，再监督训练状态模型和 BLIP 视觉语言动作策略。仿真奖励只用于评估，不用于训练。这不是从下垂状态起摆，也不涉及真实设备控制。

**标准复位下，六组非零策略均跑满 50/50；没有观察到视觉提高通过率。** 在指定的分布外扰动下，LQR 和仿射策略最稳定；标准复位下的满分不能替代鲁棒性测试。

| 策略 | 50 种子 × 200 步 | 平均回报 | 平均 ms/步 |
|---|---:|---:|---:|
| 零动作 | 0/50 | 25.0 | 0.0118 |
| LQR 专家 | 50/50 | 200.0 | 0.0130 |
| 仿射状态模型 | 50/50 | 200.0 | 0.0175 |
| 调优状态 MLP | 50/50 | 200.0 | 0.0298 |
| BLIP 有图 | 50/50 | 200.0 | 90.28 |
| BLIP 同架构无图 | 50/50 | 200.0 | 0.831 |
| BLIP 有图权重、推理置零 | 50/50 | 200.0 | 0.812 |

| 策略 | 初始角 0.03 / 0.06 / 0.09 / 0.12 / 0.15 rad（各 n=10） | 第 50 步后 +0.3 / +0.6 rad/s（各 n=10） |
|---|---|---|
| LQR 专家 | 10 / 10 / 10 / 10 / 10 | 10 / 10 |
| 仿射状态模型 | 10 / 10 / 10 / 10 / 10 | 10 / 10 |
| 调优 MLP | 4 / 0 / 0 / 0 / 0 | 0 / 0 |
| BLIP 有图 | 10 / 10 / 0 / 0 / 0 | 10 / 0 |
| BLIP 同架构无图 | 10 / 10 / 0 / 0 / 0 | 10 / 0 |

通过指达到 200 步上限且未失稳。初始角扫描的 10 个种子为 3000–3009，正负各 5，其他初始状态保持默认；角速度冲击在执行 50 个动作之后、计算第 51 个动作之前加到 `qvel[1]`。恢复定义为 `|θ| ≤ 0.01 rad` 且 `|角速度| ≤ 0.05 rad/s` 连续 10 步。峰值、恢复时间和逐回合数据见 `results/robustness.json`、`.csv`。这些是有限扰动档位，不是全局稳定边界。四维状态完整、指令始终固定，本实验不能证明视觉或语言在其他任务中无价值。

## 目录

```text
mujoco_data/      25 条 LQR 轨迹，5,000 张 PNG、manifest.jsonl、collection.json
checkpoints/     五个正式 best.pt 与逐轮 training.json
vla-checkpoint/  原 BLIP 资产、处理器配置与 SHA256SUMS（大文件另取）
results/         v2 主对比、OOD、逐步轨迹、离线审计、历史 v1 快照
  figures/       四张 1680 px 宽的定量 PNG
  *_demo.gif     专家、调优 MLP、实时图像 BLIP 的 200 步演示
ASSETS.json      数据、权重和发布结果的 SHA-256 清单
reproduce.py     校验、状态重训与闭环复现入口
runs/            本地生成物；不是正式权重来源
```

状态模型目录为 `state_affine`、`state_mlp_default`、`state_mlp_tuned`，同架构消融为 `blip_vla`、`blip_no_image`。五份 checkpoint 不依赖原机器的绝对路径。BLIP 小权重只含融合头与统计量，加载时核对并使用同一份冻结大主干。`legacy_v1_comparison.*` 保存原 10 种子历史结果，不与 v2 的 50 种子混算。

## 安装与获取权重

建议 Python 3.13。参考环境：Apple Silicon、Gymnasium 1.3.0、MuJoCo 3.14.0、PyTorch 2.14.1。安装包取决于系统和 CPU 架构；没有在 Windows/Linux 做完整复现。进入本项目目录：

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows 可用 `py -3.13 -m venv .venv`，之后把 `python` 换成 `.\.venv\Scripts\python.exe`，先执行 `-m pip install -r requirements.txt`。模型和数据就绪后可离线执行。若做完整视觉实验，整目录副本应携带 `vla-checkpoint/vla_policy.pt`；否则从项目已有 Release 的 **Assets** 下载原 `vla_policy.pt`，放到同名位置，不是下载 GitHub 的自动源码压缩包。原 863 MiB 附件无需替换。`--state-only` 不需要下载该文件，也不需要 OpenGL。

## 校验和复现

```bash
python reproduce.py --check-only                   # 只核对 SHA-256，不启动模型或仿真
python reproduce.py --state-only --check-only      # 不需要 863 MiB 主干
python reproduce.py --state-only                   # 重训仿射与调优 MLP，跑 4 组 × 50 回合
python reproduce.py --episodes 10 --device mps --output-dir runs/smoke
python reproduce.py --device mps --output-dir runs/full
```

完整方式额外跑三组 BLIP，共 7 组。可用时默认选 MPS，否则 CPU；两者都需要离屏 OpenGL。新版有图组正式实测 **90.28 ms/步**（MPS，含渲染、预处理、视觉前向和仿真步），慢于 **40 ms** 仿真周期。按该次实测，10 个完整视觉回合约需 3 分钟、50 个约 15 分钟，不含加载和重训。另做过新版 20 步 CPU 测速：和 MPS 回归并行时实测约 **709 ms/步**；这是有并行负载的短测，不是独占 CPU 性能或跨设备加速比。`blip_benchmark.json` 同时保留历史旧模型摸底（MPS 61.34、CPU 159.34 ms/步）。

视觉推理每步实时渲染、编码，只缓存固定指令的文本特征；审计数量在 JSON 中。对照逐回合比对步数、回报、是否跑满和失稳标志，不要求跨平台浮点峰值或延迟相同。

输出应为新目录。可额外加 `--collect`（重采并核查 5,000 条数据，不替换发布集）、`--gifs`（录制三段演示）、`--figures`（四张图）、`--robustness`（全部 350 个扰动回合）、`--train-blip`（重提 5,000 条冻结特征并分别重训 100 轮）。重训 BLIP 的结果另存 `comparison_retrained_blip.*`，不会混入正式对照。画图可独立运行 `python plot_phase4.py --output-dir runs/replotted`，其他平台用 `--font` 指定能显示中文的 TTF/TTC。`--state-only` 可与 `--figures` 一起使用（绘图读取已有数据），不能与需要视觉资产的额外操作组合。

## 实验口径与演示

- LQR 使用真实 RK4 控制步中心差分并求离散 Riccati 方程；全零名义姿态与实测平衡角约 −0.001667 rad 不同。双时域 200/500 步各 50/50。详细增益、旧反馈符号与限幅对照见 `results/lqr_acceptance.json`。
- 所有模型共享 20/5 整轨迹划分和种子 42（4,000/1,000 样本）；训练或验证种子不进入闭环测试。调优 MLP 使用动作归一化、余弦衰减和低权重衰减。80 轮单因素结果及早期动作误差见 `results/offline_audit.json`。
- BLIP 两训练条件共享融合架构、初值、数据顺序、优化器和超参，只切换图像是否置零。旧模型的回报不证明单一架构组件的因果作用。新版图像缺失测试和无图重训不是同一个问题。5,000 条 MPS 冻结特征预提取实测约 324 s；该缓存只用于训练。
- 打开 `results/expert_demo.gif`、`results/state_demo.gif`、`results/blip_demo.gif` 可直接演示。三段均用标准种子 1000，标注动作、摆角、位置和 `200/200 LIMIT`。GIF 播放放慢供观察，不代表实时推理速度。需要窗口时可运行 `python mujoco_vla_test.py eval --policy state --state-checkpoint checkpoints/state_mlp_tuned/best.pt --render`。
