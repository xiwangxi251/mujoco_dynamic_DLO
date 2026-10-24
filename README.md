# MuJoCo 动态线缆抓取

这是一个基于 MuJoCo 的 Franka Panda / 松灵 NERO 动态柔性线缆抓取项目，包含规则策略、
PPO 强化学习、特权专家数据采集、DynamicVLA 和视觉 Diffusion Policy。产品代码统一位于
`src/panda_cable_grasp/`，所有实验产物统一写入 `outputs/`。规则策略等通用入口默认机器人仍为 Panda；
PPO 新训练默认 NERO、垂直向下动作、`enhanced7_continuous_v1` 控制器及碰桌执行保护。NERO
使用仓库内 `assets/mujoco/nero/` 的 AgileX 官方模型和网格资源。

PPO 新训练可用 `--robot panda` 或 `--execution-profile panda` 选择 Panda 适配栈：
基座与 NERO 同为 `(0.35, 0, 0)`，使用已标定 ready 姿态、增强 full6 IK、重力补偿及
桌面保护，同时保留 Panda 原生关节速度、PD 和力矩参数。它沿用普通 PPO 的七场景、
fast 训练回合课程、2000 万步和 48 worker 默认设置。全局默认机器人仍为 NERO；
历史 Panda 配置用 `--execution-profile legacy`，续训和评估恢复保存的执行配置。

新建环境和共享命令默认使用增强7连续控制；原增强6可用
`--controller-profile enhanced6_bounded_dls_v1` 选择，原 `legacy` 也保留。
旧模型续训/评估恢复保存的控制器。版本差异见[控制器版本](docs/reference/controller_profiles.md)。

推荐使用 `--control-pipeline enhanced7_continuous_v1` 统一选择策略输出到执行器的六层配置。
最终配置和SHA256保存为 `control_pipeline_config`；显式改动显示为custom，旧记录仍按历史字段恢复。
训练、评估、规则和主要模型策略入口共用解析器，详见[完整控制线路](docs/reference/control_pipeline.md)。

默认增强7的新建 PPO 动作尺度为 `translation_delta_scale=0.018` m/步、
`yaw_delta_scale=0.080` rad/步。垂直向下模式默认采用 `yaw_control_mode=instantaneous`：
yaw 按本拍转角除以控制周期解码，不累加历史朝向目标，同时保留基于实际姿态的向下倾斜纠正。
已有 checkpoint 续训和评估保留保存的尺度与解码；旧配置缺失时恢复原 `0.010` / `0.020`
及 `accumulated_target`。新旧接口分开标记，详见[动作解码约定](docs/reference/ppo_action_decoder.md)。

新建增强7 PPO 训练默认开启 IK 内加速度约束，默认使用**软惩罚**：仅惩罚归一化后超过
标称加速度的部分，平方惩罚权重 `ik_acceleration_soft_weight` 默认为 `1.0`。
关节位置、关节速度和末端速度保持硬约束。可用 `--no-ik-acceleration-constraints` 关闭，
或用 `--ik-acceleration-constraint-mode hard` 显式选择历史硬约束模式。
`--ik-acceleration-soft-weight` 可调整软惩罚权重；这些值均写入 `rl_config`。
续训和回放恢复保存值：旧配置缺少开关时保持关闭；旧配置已开启而缺少模式时保持硬约束。
参考配置同样恢复保存的模式。经过上述协调 IK 的目标在第四步检查后直接接受，
不再重复做机械臂加速度、速度和位置限幅；第三步同时传递指令速度，供历史记录及诊断使用。
夹爪速度限制、启动等待和第五步实际速度/桌面保护保留。未经过协调 IK 的控制路径仍使用
原公共限幅。详见[IK 加速度软约束](docs/reference/ppo_ik_soft_acceleration.md)。

## 快速开始

推荐使用 Python 3.10+。在仓库根目录安装：

```bash
python -m pip install -e ".[rl,dynamicvla,diffusion,dev]"
```

运行一个无头规则策略实验：

```bash
panda-cable-grasp --headless --trials 1
```

选择松灵 NERO：

```bash
panda-cable-grasp --headless --robot nero --trials 1
```

`panda-cable-benchmark`、`panda-cable-rl-train`、`panda-cable-rl-eval`、
`panda-cable-dynamicvla`、`panda-cable-diffusion-eval` 和运动诊断命令同样支持
`--robot nero`。已有 Panda checkpoint 不能直接视为 NERO checkpoint，NERO 训练或评估应
使用对应机器人采集/训练的模型。

运行测试：

```bash
python -m unittest discover -s tests -t . -p "test_*.py"
```

## 各方法与代码入口

下表是仓库内几种方法的实现位置和运行方式。**想在真机上用的先看最后一列**：
MuJoCo 环境只存在于仿真，真机上能复用的是训练好的 checkpoint、观测/动作
契约和感知模型——需要真实点云/RGB 与机器人位姿反馈替代仿真状态。

| 方法 | 实现位置 | 观测输入 | 真机可部署性 |
|---|---|---|---|
| 规则策略（scripted） | `src/panda_cable_grasp/policies/scripted.py` `DynamicCableGraspPolicy` | 仿真特权线缆状态 | ❌ 读仿真状态，仅作基准/专家数据源 |
| PPO（特权状态） | `src/panda_cable_grasp/rl/`（`--observation-mode` 默认低维状态） | 仿真特权状态 | ❌ 同上 |
| PPO（点云） | `rl/pointcloud.py` + `rl/train.py --observation-mode pointcloud` | 深度相机点云 | ✅ 需真实深度点云 + 机器人状态 |
| DynamicVLA | `dynamicvla/adapter.py` `DynamicVLATaskSpaceAdapter`；模型权重在外部 DynamicVLA 仓（服务器 130） | 对侧+腕部 RGB、末端位姿 | ✅ 需真实双相机 RGB + ee pose |
| Diffusion Policy | `diffusion_policy/`（`model.py`/`runner.py`/`train.py`） | 对侧+腕部 RGB、末端位姿（内部转 euler delta） | ✅ 同上 |
| π0.5 微调 | 外部仓 `panda_cable_pi05`（服务器 130 `/data/hxai/panda_cable_pi05`） | RGB + 状态 | ✅ 同上 |
| OccDyn-DLO 感知 | `perception/model.py` `DLOStateEstimator`、`perception/closed_loop.py` `PerceptionStack`、`tools/perception/` | 世界系点云 + 自身上一帧输出 | ✅ 纯感知模块，点云→DLO 节点状态 |
| TrackDLO 基线 | 独立仓 `dlo_state_estimation/` | 点云 | ✅ 对比基线 |

### 真机部署注意

- **特权方法不能直接上真机**：scripted / 状态 PPO / 特权 expert 读的是
  MuJoCo 线缆节点真值，真机没有对应信号。它们的价值是 benchmark 基准和
  为视觉方法产训练数据。
- 视觉方法（DynamicVLA / Diffusion / π0.5）部署时需要：真实对侧与腕部
  RGB、末端执行器位姿（前向运动学），以及把策略输出的任务空间 delta 命令
  转成机器人关节目标的 IK/控制器——`dynamicvla/adapter.py` 的适配器定义了
  该契约（`[xyz, euler_xyz]` 状态、`[dxyz, deuler_xyz, gripper]` 动作块）。
- 点云方法需要把真实深度相机的点云变换到世界系并下采样到策略输入规格。
- 感知模块（OccDyn-DLO）本身不依赖仿真物理，可直接对真实点云做 DLO 状态
  估计；`tools/perception/` 下有推理与可视化脚本。
- 已训练 checkpoint 在服务器上：151 `outputs/`（PPO/DP/感知）与 130
  DynamicVLA/π0.5 产物目录；本地仓不含权重文件。

## 常用命令

规则策略与诊断：

```bash
panda-cable-grasp --headless --trials 5 --seed 20280804
panda-cable-benchmark --methods scripted expert --suite core --episodes 20 \
  --scenario-workers 2 --envs-per-scenario 4
panda-cable-replay --help
panda-cable-motion-diagnostics --help
```

PPO 训练与评估：

普通 PPO 和指定点 PPO 的新训练共用 NERO 执行默认值；奖励、任务类型和场景分别配置。
增强控制器的末端目标角速度上限与外层执行上限均为 `4 × 速度倍率 rad/s`；
这是末端旋转约束，各关节仍分别遵守自身的速度上限。
复现 Panda 历史执行配置请加 `--execution-profile legacy`。续训默认从 checkpoint 旁的
`training_config.json` 恢复执行配置，缺失信息时要求显式补齐；单项命令行参数优先。
启动日志和配置文件记录最终执行配置及其来源，详见[默认配置规则](docs/experiments/policies/target_node_ppo_defaults.md)。

普通 PPO 新训练默认使用 `session_height_v1`，可通过 `--ordinary-reward-profile legacy`
显式选择旧方案；续训及配置文件保留保存的奖励 profile。普通任务的
`legacy` / `session_height_v1` 会结算松脱后回落的线缆抬起比例奖励，
并记录 `cable_lift_reward_version`，详见[比例奖励结算规则](docs/experiments/policies/cable_fraction_release_credit_20261021.md)。
`session_height_v1` 的接近、对齐奖励也在夹持和松脱期间连续结算，详见
[接近与对齐结算规则](docs/experiments/policies/ordinary_continuous_approach_20261021.md)。
该默认方案的物理滑脱及歧义断开不再额外扣 3 分，明确主动开爪的 −8 保留，详见
[松脱罚分规则](docs/experiments/policies/ordinary_release_penalties_20261021.md)。

新建普通 `session_height_v1` PPO 训练默认开启 `--lift-only-mode`，公开成功判定只看目标线缆：
最高节点世界系高度超过 0.14 m、至少 18% 节点超过 0.055 m，并连续保持 0.8 s；不要求
抓取分类器确认、夹爪接触或末端距离。它还会让 `session_height_v1` 的高度、线缆比例和保持奖励
直接依据目标线缆几何量结算。该模式仅适用于普通 `session_height_v1` 任务，训练配置会保存，
续训与评估会沿用保存值，显式 RLConfig 参考文件也保留原值，历史缺失字段仍关闭。
可用 `--no-lift-only-mode` 恢复抓取门控的成功判定与奖励；其它奖励 profile 和指定节点任务不自动开启。

```bash
panda-cable-rl-train --device cpu
# 可选：恢复抓取门控的成功判定与普通任务奖励
panda-cable-rl-train --device cpu --no-lift-only-mode
panda-cable-rl-eval --model outputs/rl/train/ppo_dlo_baseline_v4/best_model.zip --headless
```

`--workers` 是并行 MuJoCo 环境进程数，不是 GPU 数。服务器上应从较小数值开始，
逐级测试 8、12、16……，根据总采样吞吐、内存和 CPU 利用率决定，而不是直接设为
CPU 线程总数。`--eval-workers` 独立控制严格评估的并行环境数，设为 1 时串行评估。

特权专家和 DynamicVLA：

```bash
panda-cable-expert-collect --help
panda-cable-dataset-convert --help
panda-cable-dataset-check --help
panda-cable-finetune --help
panda-cable-dynamicvla --help
```

Diffusion Policy（输入与 DynamicVLA 相同：对侧/腕部两路 RGB 加末端位姿）：

```bash
panda-cable-diffusion-train outputs/datasets/privileged_expert/<run> \
  --output outputs/diffusion_policy/train/cable_dp --epochs 2000 --device cuda
panda-cable-diffusion-eval \
  --model outputs/diffusion_policy/train/cable_dp/checkpoint_best.pt \
  --scenario id_static --trials 20 --headless --device cuda
```

该实现以 `[xyz, euler_xyz]` 状态和 `[dxyz, deuler_xyz, gripper]` 相对
delta 动作块为契约（与 DynamicVLA 一致），预测 16 步动作块，每次执行
8 步后重规划；执行端复用 DynamicVLA 的任务空间 IK 和安全限幅。详细说明见
[`docs/experiments/policies/diffusion_policy.md`](docs/experiments/policies/diffusion_policy.md)。

并行采集时，`--workers` 控制并行场景数，`--envs-per-scenario` 控制每个场景
内部的独立 MuJoCo 环境数。采集器会实时显示 attempts/h、successes/h 和 ETA，并可用
`--resume --run-name <名称>` 续跑中断任务。当前实验状态和各方法的实验文档入口见
  [项目状态](../docs/project_status.md)。

这些命令由 `pyproject.toml` 注册。Python 代码应直接从
`panda_cable_grasp` 包导入；旧的根目录转发脚本和
`rl.*`、`privileged_expert.*`、`dynamicvla_finetune.*` 兼容入口已退役。

## 项目结构

```text
panda_cable_grasp/
├── assets/mujoco/               # MuJoCo XML 模型
├── configs/                     # 训练和集成配置
├── docs/                        # 当前文档、实验索引和运行说明
├── outputs/                     # 录像、模型、指标和数据集（不入 Git）
├── src/panda_cable_grasp/
│   ├── cli/                     # 用户命令入口
│   ├── env/                     # 物理环境与运动学
│   ├── policies/                # 规则策略
│   ├── scenarios/               # 固定实验场景注册表
│   ├── rl/                      # PPO 环境、训练、评估和指标
│   ├── evaluation/              # 基准测试、诊断和失败分类
│   ├── expert/                  # 特权专家
│   ├── dynamicvla/              # DynamicVLA 适配与微调工具
│   └── diffusion_policy/        # 视觉 Diffusion Policy、数据集与训练
├── tests/unit/                  # 快速、隔离的单元测试
├── tests/integration/           # MuJoCo/RL 集成测试
└── tools/                       # 安装检查、消融、录像和启动工具
```

完整模块关系见[架构说明](docs/reference/architecture.md)，当前目标、路线、进度和问题见
[项目状态](../docs/project_status.md)。

## 输出目录

PPO多worker训练默认采用固定配额异步采样；`--sampler sync`可恢复逐步同步。
配额、尾批、回调及恢复约定见[PPO采样后端](docs/reference/ppo_sampling.md)。

普通 PPO 新训练默认使用与场景摆放扇区 B 相同的固定截面约束：圆心(0.35,0)m、
半径0.28～0.56m、角度−30°～70°，TCP离桌面0.005～0.20m内每个高度相同。
该范围是粗略操作边界；续训默认保留原工作区。见[动作工作区](docs/reference/ppo_action_workspace.md)。

普通 PPO 按默认 NERO/state 配置从零训练时，默认启用 `cable_x075_v1` 七场景 rollout
能力课程，使用训练回合数据晋级，独立评估频率和 worker 均为0；训练结束也不补跑评估。
训练预算默认2000万步，训练worker默认48个；可用 `--timesteps` 和 `--workers` 显式覆盖。
显式场景/课程、参考配置和续训采用各自设置，覆盖与恢复规则见[训练默认模式](docs/reference/ppo_training_defaults.md)。
晋级配置默认使用 `fast`。通过前14阶段后进入七场景自适应
混合训练：每50万步按近期成功率调整采样比例，每类8%～30%，单次最多变化3个百分点。
`--rollout-gate-profile strict` 使用严格晋级；`consolidate` 使用快速晋级及固定比例巩固。
自适应采样及恢复约定见[采样后端](docs/reference/ppo_sampling.md)。
仿真特权未来轨迹可用`--future-geometry`显式开启，默认关闭；
协议与checkpoint约定见[可选未来观测](docs/reference/ppo_future_geometry.md)。

- `outputs/scripted/`：规则策略录像与状态。
- `outputs/benchmarks/`：基准实验 CSV、manifest 和模型快照。
- `outputs/rl/train/`：PPO checkpoint、TensorBoard 和评估结果。
- `outputs/rl/eval/`：PPO 评估录像与状态。
- `outputs/diagnostics/`：运动诊断。
- `outputs/datasets/`：专家数据和转换后的数据集。

旧目录到新目录的实际迁移记录保存在 `outputs/migration_manifest.json`。迁移过程没有
删除实验数据。

## 设计约束

- 成功由底层物理环境统一判定，训练封装不能降低任务门槛。
- PPO 观测不包含特权目标线段；特权信息只允许用于专家数据生成和诊断。
- 场景、随机种子、奖励分量和失败原因必须写入实验产物，保证结果可复现。
- 涉及线缆材料、碰撞尺寸、摩擦或成功阈值的改动，应作为独立实验处理。

## 文档索引

- [项目目标、整体规划、进度和问题](../docs/project_status.md)（仓库外，项目根 `docs/`）
- [文档目录结构与导航](docs/README.md)
- [环境端进度](docs/environment.md)
- [实验索引与实验记录](docs/experiments/README.md)（按 `policies/`、`perception/`、`scenes/` 分类）
- [架构、评测、协议、部署参考](docs/reference/)

实验记录按类别存放于 `docs/experiments/policies/`（策略与端到端方法）、
`docs/experiments/perception/`（感知）和 `docs/experiments/scenes/`（对象与场景）。

文档分工：README 只负责安装和导航；本仓库 `docs/` 只保存实验结果类文档与代码参考；
整体规划类文档（`project_status.md`、论文计划、仓库 AGENTS 约定等）位于仓库之外的
项目根 [`../docs/`](../docs/)（规划类在 [`../docs/plans/`](../docs/plans/)）；
`experiment_protocol.md` 维护冻结规则；方法实验文档保留必要的过程和结果。过期内容通过
Git 历史追溯，不在当前文档树中重复保存。
