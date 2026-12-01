# DynaDLO v2：动态柔性线缆抓取基准

本仓库（分支 `release/benchmark-v2-slim`）是面向 **动态柔性线状物体（DLO）抓取** 的统一 MuJoCo 研究基准。围绕 **松灵 NERO（主本体）** 与 **Franka Panda（跨本体兼容）** 两台 7-DOF 机械臂，提供 **12 个标准化场景（6 个核心 ID + 6 个 S4 分布外 OOD）**、全方法统一的 **25 Hz 控制与 0.80 s 预热契约**、**7 类下游基线方法**，以及策略无关的 **通用示范数据采集与格式转换链路**。

> **文档导航**
> - [基准物理与协议规范](docs/reference/benchmark_specification.md)：线缆离散模型、12 场景定义、NERO 50 种子运动指纹表、S4 OOD 实测标定表、统一执行与成功判定协议。
> - [基线方法、评测与数据采集指南](docs/reference/methods_and_evaluation.md)：7 个基线的输入输出公平性对照、统一评测与延迟消融、通用采集器与四套训练格式转换、基于 `BasePolicy` 扩展新策略。
> - [代码架构与 CLI 索引](docs/reference/architecture.md)：瘦身后的模块目录树、各层职责边界、全部 16 个注册 CLI 与测试套件说明。
> - [文档总导航](docs/README.md) · [实验与标定报告](docs/experiments/README.md)

---

## 1. 核心特性一览

| 维度 | 冻结规格 |
|---|---|
| **支持机器人** | 默认 **`nero`**，全链路兼容 **`panda`**（所有入口统一 `--robot {nero,panda}`） |
| **物理与控制频率** | MuJoCo 仿真步长 `0.002 s`（500 Hz）；全方法统一策略控制频率 **`25 Hz`**（`frame_skip = 20`，`control_dt = 0.04 s`） |
| **唯一控制管线** | **`enhanced7_continuous_v1`**（每控制步 20 个 500 Hz 子步连续投影 + `TableExecutionGuard` 防撞桌护栏） |
| **线缆物理离散** | 固定弧长步距 **`spacing_020_v1`**（`0.02 m`/节；支持变长动态重建全段桌面摩擦对） |
| **统一时序契约** | 所有动态场景 `t = 0.0 s` 开动；机械臂统一于 **`t = 0.80 s`**（第 20 步）解锁；默认回合上限 **`6.3 s`** |
| **初始形状复位** | `S1` / `S2a` / `S2b` 支持预烘焙稳态 `cable_qpos` 形状库，实现 **0 步瞬时复位**（静态残差 `< 0.5 mm`） |
| **正式基线（7 类）** | `Scripted`、`PPO-State`、`PPO-PC`、`Visual Diffusion Policy`、`Low-Dim Diffusion Policy`、`DynamicVLA`、`$\pi_{0.5}$` |

---

## 2. 12 个标准化场景总览

### 2.1 核心 ID 场景（6 场景，`--suite core` / `--scene-family cable_motion_v1`）

| 编号 | 注册名 | 类别 | 初始形态 | 驱动机制 |
|---|---|---|---|---|
| **S1** | `cable_static_v1` | 静态 | 复杂静态形状库 | 静止 |
| **S2a** | `cable_directed_motion_v1` | 整体运动 · 匀速直线 | 复杂形状库 | L1 单程匀速 `surface_velocity_v1`（`0.19–0.36 m/s`） |
| **S2b** | `cable_random_motion_v1` | 整体运动 · 随机 | 复杂形状库 | 参数化平滑 OU 有界随机游走 + 扇区软边界（无外部回放库） |
| **S3a** | `cable_periodic_deformation_v1` | 纯形变 · 周期 | 相位匹配正弦初态 | 单波局部 Z 弯角闭环（`12°`, `0.49 Hz`）+ 可恢复软围栏 |
| **S3b** | `cable_two_wave_deformation_v1` | 纯形变 · 双波 | 打开初态 | 逆向双波内弯矩 `TWO_WAVE_LOCAL_Z` + 可恢复软围栏 |
| **S4** | `cable_combined_motion_v1` | 整体运动＋形变 | 打开初态 | `S2a` 匀速平移 + `S3b` 双波形变 |

### 2.2 S4 分布外 OOD 场景（6 场景，`--suite ood`）

全部 OOD 场景继承 `S4` 物理底座，通过无臂物理诊断按实测运动学指标离线反演标定，并在公共环境构造入口 `build_env_config()` 中按 `(scenario_id, seed)` 确定性展开：

| OOD 轴 | 注册名（低 / 高） | 标定冻结区间 / 工作点 | 核心验证目标 |
|---|---|---|---|
| **几何长度** | `ood_s4_length_low` / `ood_s4_length_high` | 长度倍率 `0.55–0.85×` / `1.15–1.50×`（约 22–60 节） | 变弧长与变节点数几何泛化 |
| **柔顺度 / 刚度** | `ood_s4_stiffness_low` / `ood_s4_stiffness_high` | 软：刚度 `0.20–0.50×` + 阻尼 `0.50×` + 力矩 `0.015 Nm`；硬：刚度 `18–25×` + 阻尼 `1.0×` + 力矩 `0.0187 Nm` | 曲率 `+21.1%` / `-29.9%` 的软硬形变泛化 |
| **综合运动速度** | `ood_s4_speed_low` / `ood_s4_speed_high` | 平移 `0.70×` + 双波 `0.0124 Nm` / 平移 `1.35×` + 双波 `0.0250 Nm @ (0.35, 0.525) Hz` | 留出实测 `v_rms` 达 ID 的 `0.708×` / `1.362×` |

> 完整物理定义、50 种子运动指纹与 OOD 标定数据见 [基准物理与协议规范](docs/reference/benchmark_specification.md)。

---

## 3. 环境安装与资产准备

### 3.1 安装依赖

```bash
python -m pip install -e ".[rl,dynamicvla,diffusion,dev]"
```

- **NERO 网格资产**：随仓库内置于 `assets/mujoco/nero/`。
- **Panda 网格资产**：使用 `mujoco_menagerie` 的 Franka Emika Panda 资产；运行 `--robot panda` 时设置环境变量：
  ```bash
  export MUJOCO_MENAGERIE_PATH=/path/to/mujoco_menagerie
  ```

### 3.2 初始形状库（用于 `S1` / `S2a` / `S2b`）

- 训练与测试使用**严格隔离**的形状库资产（测试为冻结 50 形状库，对应验证种子 `20260804–20260853`；训练为独立 300 形状库）。
- 将形状库放入 `outputs/motion_banks/`，或在 CLI 中显式传入 `--initial-shape-bank-dir <dir>`（严格评测时建议加 `--initial-shape-seed-fallback error`）。
- 如仅有未预烘焙的旧 NPZ，可一次性离线烘焙稳态 `cable_qpos` 以启用 0 步瞬时复位：
  ```bash
  python -m panda_cable_grasp.env.bake_initial_shapes SOURCE.npz OUTPUT.npz --workers 4
  ```

### 3.3 安装冒烟自检

```bash
python -m pytest -q
panda-cable-benchmark --help
panda-cable-collect --help
```

---

## 4. 常用命令速查

### 4.1 无臂物理诊断

```bash
# 诊断 6 个核心 ID 场景（默认 NERO，50 Hz 物理采样，0.80–6.30 s 窗口）
panda-cable-motion-diagnostics \
  --suite core --seeds 20 --workers 4 \
  --initial-shape-bank-dir /path/to/eval_banks \
  --output outputs/diagnostics_core
```

### 4.2 统一评测驱动（支持全部 7 类基线与延迟消融）

新增的可插拔 `rule_v2` 与原 `scripted` 并列，提供 `mid_immediate`、
`geom_immediate`、`geom_timing` 三档选点与时机消融；调用和录档契约见
[方法与评测指南](docs/reference/methods_and_evaluation.md#41-rule_v2选点时机与执行器)。
`rule_v2` 当前仅支持零决策延迟。

```bash
# 1) 评估 Scripted（全部 12 场景，默认 NERO，录全局高清视频与轨迹）
panda-cable-benchmark \
  --methods scripted --suite all --episodes 50 --seed 20260804 \
  --initial-shape-bank-dir /path/to/eval_banks \
  --initial-shape-seed-fallback error \
  --output outputs/eval_scripted_nero

# 2) 评估 PPO-State / PPO-PC（自动按模型观测空间识别状态或点云策略）
panda-cable-benchmark \
  --methods ppo --ppo-model /path/to/ppo_model.zip \
  --suite all --episodes 50 --seed 20260804 \
  --initial-shape-bank-dir /path/to/eval_banks \
  --output outputs/eval_ppo

# 3) 评估 Visual DP / Low-Dim DP（可选 --decision-delay-steps 做统一延迟消融）
panda-cable-benchmark \
  --methods diffusion_policy --diffusion-policy-model /path/to/dp.pt \
  --suite all --episodes 50 --seed 20260804 --decision-delay-steps 0 \
  --output outputs/eval_dp

# 4) 评估远程 DynamicVLA 或 π0.5（或跨本体切换 --robot panda）
panda-cable-benchmark \
  --methods pi05 --policy-host 127.0.0.1 --policy-port 8000 \
  --suite core --robot panda --episodes 20 --seed 20260804 \
  --output outputs/eval_pi05_panda
```

### 4.3 PPO 训练与独立评估

```bash
# 训练 PPO-State（NERO，6 个核心 ID 场景，使用独立 300 形状训练库）
panda-cable-rl-train \
  --robot nero --training-distribution id --rollout-ability-curriculum \
  --initial-shape-bank-dir /path/to/train_banks \
  --output outputs/train_ppo_state

# 训练 PPO-PC（RGB-D 点云，默认 25 Hz 每步刷图、0 传感延迟）
panda-cable-rl-train \
  --robot nero --observation-mode pointcloud --training-distribution id \
  --initial-shape-bank-dir /path/to/train_banks \
  --output outputs/train_ppo_pc

# 独立 RL 评估入口
panda-cable-rl-eval \
  --model /path/to/ppo_model.zip --suite all --episodes 50 --seed 20260804 \
  --initial-shape-bank-dir /path/to/eval_banks
```

### 4.4 通用示范数据采集与模仿 / VLA 训练

```bash
# 1) 使用 Scripted 或训练好的 PPO 采集 25 Hz 双相机成功示范（支持断点续采）
panda-cable-collect \
  --policy ppo --model /path/to/ppo_state.zip \
  --scenario cable_two_wave_deformation_v1 --robot nero \
  --successes 50 --max-attempts 200 --workers 4 \
  --output outputs/demos/s3b

# 2) 训练 Visual Diffusion Policy（默认 160×120 双相机）与 Low-Dim DP
panda-cable-diffusion-train --dataset outputs/demos/s3b --output outputs/dp_rgb
panda-cable-lowdim-diffusion-train --dataset outputs/demos/s3b --output outputs/dp_lowdim

# 3) 转换为 25 Hz LeRobot v2.1 格式（供 DynamicVLA 与 OpenPI π0.5 共用）并校验
panda-cable-dataset-convert outputs/demos/s3b --output outputs/lerobot_v21 --target-fps 25
panda-cable-dataset-check --dynamicvla-root /path/to/DynamicVLA --dataset outputs/lerobot_v21
```

---

## 5. 全部注册 CLI 入口（16 个）

| CLI 命令 | 用途 |
|---|---|
| `panda-cable-grasp` | 单回合运行与调试 `Scripted` 规则抓取策略 |
| `panda-cable-benchmark` | 统一多方法多场景批量评测主入口（含 OOD 采样与延迟消融） |
| `panda-cable-replay` | 从 `FULLPHYSICS` 轨迹重放或重渲染离线视频 |
| `panda-cable-motion-diagnostics` | 无臂物理与运动指纹诊断工具 |
| `panda-cable-rl-train` | `PPO-State` / `PPO-PC` 训练入口 |
| `panda-cable-rl-eval` | `PPO-State` / `PPO-PC` 独立评测入口 |
| `panda-cable-collect` | 策略无关 25 Hz 通用示范数据采集器（`scripted` / `ppo`） |
| `panda-cable-diffusion-train` | 视觉 `Diffusion Policy`（160×120 RGB）训练入口 |
| `panda-cable-diffusion-eval` | 视觉 `Diffusion Policy` 独立评测入口 |
| `panda-cable-lowdim-diffusion-train` | `Low-Dim Diffusion Policy` 训练入口 |
| `panda-cable-lowdim-diffusion-eval` | `Low-Dim Diffusion Policy` 独立评测入口 |
| `panda-cable-dynamicvla` | `DynamicVLA` 独立远程评测客户端 |
| `panda-cable-pi05` | OpenPI `$\pi_{0.5}$` 独立远程评测客户端 |
| `panda-cable-dataset-convert` | 将采集示范转换为 25 Hz LeRobot v2.1 格式（兼容 DynamicVLA / OpenPI） |
| `panda-cable-dataset-check` | 使用 DynamicVLA 原生读取器校验转换后的训练/测试数据集 |
| `panda-cable-finetune` | 启动 DynamicVLA 微调流程 |

---

## 6. 历史版本溯源

本分支聚焦于收束后的 12 场景 benchmark v2 代码底座，已移除退役的 `expert/`、`perception/`、`vision_student/`、多生物体仿真（`env/objects.py`）、外部刚体轨迹回放（`rigid_replay_v1`）及历史场景族。如需复现旧实验或查阅历史模块，请切换到验收基点 `381e0b8` 或归档前的 `dev` 分支。
