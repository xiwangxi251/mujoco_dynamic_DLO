# 代码架构与 CLI 索引

本文档描述瘦身后的 `release/benchmark-v2-slim` 分支代码结构、模块职责边界、全部 16 个注册命令行入口以及测试组织方式。

---

## 1. 仓库顶层布局

```text
.
├── assets/mujoco/                 # MuJoCo XML 与网格资产
│   ├── panda_cable_grasp.xml      # 基准桌面与 0.80 m 线缆复合体模板
│   ├── panda.xml                  # Panda 模型（link0_c 已关闭碰撞，与 NERO 对齐）
│   └── nero/                      # 松灵 NERO 模型与内置网格资产
├── configs/                       # 工作空间几何与策略配置资产
├── docs/
│   ├── README.md                  # 文档总导航
│   ├── environment.md             # 底层环境实现细节
│   ├── reference/                 # 冻结规范（benchmark_specification / methods_and_evaluation / architecture 等）
│   └── experiments/               # 标定报告与验收记录
├── src/panda_cable_grasp/         # 核心 Python 包
├── tests/                         # 单元测试与集成测试
├── tools/                         # 辅助实验与评测脚本
└── pyproject.toml                 # 依赖配置与 16 个注册 CLI
```

---

## 2. `src/panda_cable_grasp/` 核心模块树与职责

```text
src/panda_cable_grasp/
├── scenarios/                     # 场景注册与 OOD 确定性采样（单一事实源）
│   └── registry.py                # 6 ID + 6 S4 OOD（共 12 场景）、sample_for_episode、requires_per_episode_model
├── env/                           # MuJoCo 环境、动力学驱动与执行护栏
│   ├── factory.py                 # 公共建环境入口 build_env_config()（自动展开 OOD 采样与参数护栏）
│   ├── environment.py             # CableGraspEnv：物理仿真、接触与纯摩擦抓取成功判定
│   ├── cable_discretization.py    # spacing_020_v1 变长离散、动态 size 更新与全段桌面摩擦对重建
│   ├── bounded_random_walk.py     # S2b 参数化平滑 OU 有界随机游走与扇区/桌面软边界
│   ├── two_wave_drive.py          # S3a 单波弯角闭环（SingleBendWave）与 S3b/S4 双波内弯矩
│   ├── surface_drive.py           # S2a/S4/S2b 桌面支撑门控速度反馈驱动（surface_velocity_v1）
│   ├── initial_shape_bank.py      # 初始形状库加载与首次按需沉降缓存
│   ├── bake_initial_shapes.py     # 离线预烘焙稳态 cable_qpos（0 步瞬时复位）
│   ├── sector_placement.py        # 统一工作空间扇区 STATIC_SECTOR 定义与采样
│   ├── control_pipeline.py        # 唯一控制管线 enhanced7_continuous_v1（25 Hz, frame_skip=20）
│   ├── control.py                 # solve_bounded_full6、IKExecutionCommand 与控制配置
│   ├── execution_reference.py     # 500 Hz 连续轨迹参考与 ContinuousExecutionGuard
│   ├── table_execution_guard.py   # 防撞桌执行护栏 TableExecutionGuard
│   ├── kinematics.py / pose_yaw_control.py / contact_cache.py / recovery.py / workspace_geometry.py
├── policies/                      # 规则抓取策略与插件接口
│   ├── base.py                    # 可插拔 BasePolicy 协议
│   └── scripted.py                # DynamicCableGraspPolicy 规则基线
├── rl/                            # 强化学习（PPO-State / PPO-PC）
│   ├── environment.py             # RLCableGraspEnv（5D 竖直向下增量、25 Hz 缩放、训练期禁止变拓扑 OOD）
│   ├── pointcloud.py              # DLOPointCloudObservation（默认 1 步刷图、0 传感延迟）与 PointNet++ 编码器
│   ├── gripper_visibility.py      # 迁出后的夹爪可见性控制辅助类
│   ├── train.py / evaluate.py     # PPO 训练与独立评估（支持 OOD 逐回合重建编译模型）
│   └── action_workspace.py / target_*.py / workspace.py / ...
├── diffusion_policy/              # 视觉 DP 与低维 DP
│   ├── config.py                  # Visual DP 默认配置（160×120 双相机、obs=2、pred=16、act=8）
│   ├── model.py / dataset.py / dynamicvla_dataset.py / train.py / runner.py
│   └── lowdim.py / lowdim_train.py # Low-Dim DP（58D 关键点状态，按编译模型计算夹爪阈值）
├── dynamicvla/                    # 任务空间适配器与 VLA 微调工具
│   ├── adapter.py                 # DynamicVLATaskSpaceAdapter（双机器人统一走 enhanced7 + IKExecutionCommand）
│   └── finetune/                  # convert_dataset.py（LeRobot v2.1）/ check_dataset.py / launch_finetune.py
├── dataset/                       # 策略无关的通用示范数据采集器
│   ├── collect.py                 # panda-cable-collect：25 Hz 双相机采集、成功配额与安全续采
│   └── index.py                   # 成功回合索引过滤
├── evaluation/                    # 统一评测、诊断与录制框架
│   ├── protocol.py                # 共享 0–0.80 s 预热循环 warmup_transitions() 与统一成功口径 episode_outcome()
│   ├── benchmark.py               # 7 方法统一批量评测（含 OOD 逐回合重建与 --decision-delay-steps）
│   ├── remote_policy.py           # DynamicVLA / OpenPI π0.5 统一远程策略封装
│   ├── motion_diagnostics.py      # 无臂物理与运动指纹诊断
│   ├── recording.py / human_recording.py / replay.py # 原生高清 H.264 录档与 FULLPHYSICS 重放
│   └── failure_taxonomy.py / control_recovery.py / defaults.py
└── cli/                           # 独立方法评测入口
    ├── run_grasp.py
    ├── run_diffusion_policy.py
    ├── run_lowdim_diffusion_policy.py
    ├── run_dynamicvla.py
    └── run_pi05.py
```

> **已在本分支移除的退役模块**：`expert/`、`perception/`、`vision_student/`、`env/objects.py`、`env/replay_bank.py`、`env/force_replay.py`、旧控制管线（`legacy` / `enhanced6_bounded_dls_v1`）、`geometric_safety_filter` 及历史场景族。如需回溯历史实现，请查阅验收基点 `381e0b8` 或归档前 `dev` 分支。

---

## 3. 注册 CLI 入口完整索引（`pyproject.toml`）

全部 16 个入口均支持 `--help` 自检，默认机器人统一为 `nero`（均支持 `--robot panda`）：

| 分组 | 命令名 | 对应入口函数 |
|---|---|---|
| **统一评测与诊断** | `panda-cable-benchmark` | `panda_cable_grasp.evaluation.benchmark:main` |
| | `panda-cable-motion-diagnostics` | `panda_cable_grasp.evaluation.motion_diagnostics:main` |
| | `panda-cable-replay` | `panda_cable_grasp.evaluation.replay:main` |
| **规则策略** | `panda-cable-grasp` | `panda_cable_grasp.cli.run_grasp:main` |
| **强化学习（PPO）** | `panda-cable-rl-train` | `panda_cable_grasp.rl.train:main` |
| | `panda-cable-rl-eval` | `panda_cable_grasp.rl.evaluate:main` |
| **示范采集与格式转换** | `panda-cable-collect` | `panda_cable_grasp.dataset.collect:main` |
| | `panda-cable-dataset-convert` | `panda_cable_grasp.dynamicvla.finetune.convert_dataset:main` |
| | `panda-cable-dataset-check` | `panda_cable_grasp.dynamicvla.finetune.check_dataset:main` |
| | `panda-cable-finetune` | `panda_cable_grasp.dynamicvla.finetune.launch_finetune:main` |
| **Diffusion Policy** | `panda-cable-diffusion-train` | `panda_cable_grasp.diffusion_policy.train:main` |
| | `panda-cable-diffusion-eval` | `panda_cable_grasp.cli.run_diffusion_policy:main` |
| | `panda-cable-lowdim-diffusion-train` | `panda_cable_grasp.diffusion_policy.lowdim_train:main` |
| | `panda-cable-lowdim-diffusion-eval` | `panda_cable_grasp.cli.run_lowdim_diffusion_policy:main` |
| **远程 VLA 客户端** | `panda-cable-dynamicvla` | `panda_cable_grasp.cli.run_dynamicvla:main` |
| | `panda-cable-pi05` | `panda_cable_grasp.cli.run_pi05:main` |

另提供模块级工具入口：
- `python -m panda_cable_grasp.env.bake_initial_shapes SOURCE OUTPUT --workers 4`：离线预烘焙初始形状库稳态 `cable_qpos`。

---

## 4. 数据流与调用层级

```text
ScenarioConfig (scenarios/registry.py: 6 ID + 6 S4 OOD)
        │
        ▼ sample_for_episode(seed)
build_env_config() (env/factory.py)
        │
        ▼ spaced_cable_xml() + enhanced7_continuous_v1 (25 Hz)
CableGraspEnv (env/environment.py: 500 Hz MuJoCo + ContinuousExecutionGuard)
        ├──► policies/scripted.py (or custom BasePolicy)
        ├──► rl/environment.py (+ rl/pointcloud.py) ──► PPO-State / PPO-PC
        ├──► dynamicvla/adapter.py ──► Visual DP / Low-Dim DP / DynamicVLA / π0.5
        └──► evaluation/benchmark.py & dataset/collect.py
                 ├──► episodes.csv / summary.json / manifest.json / FULLPHYSICS + 1280×960 H.264
                 └──► dynamicvla/finetune/convert_dataset.py ──► 25 Hz LeRobot v2.1
```

---

## 5. 核心测试套件

- **单元测试（`tests/unit/`）**：场景注册、25 Hz `enhanced7` 控管线、点云 1 步零延迟默认值、DP 160×120 配置、Stage 5 统一契约（`test_stage5_contract.py`）等；
- **集成测试（`tests/integration/`）**：
  - `test_converged_cable_motion.py`：6 核心场景物理、OU 边界、双机器人基座与步进；
  - `test_benchmark_25hz.py`：25 Hz 执行、0.80 s 预热零推理、Panda/NERO 无臂轨迹一致、预烘焙零步复位；
  - `test_cable_table_friction.py`：变长线缆（`0.55 / 1.0 / 1.50`）总长、节段数与全段五维桌面摩擦校验；
  - `test_s4_ood_registry.py`：6 个 S4 OOD 注册、跨 CLI 同一 seed 编译模型一致性、RL 训练拒收变模型 OOD 护栏；
  - `test_evaluation_recording.py`：录档与决策轨迹字段完整性校验。
