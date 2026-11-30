# DynaDLO v2 基准物理与协议规范

本文档冻结 `release/benchmark-v2-slim` 分支的物理仿真模型、12 个标准化场景（6 ID + 6 `S4` OOD）、离线标定数据与统一执行/评测协议，供实验复现与论文方法/附录撰写直接引用。

---

## 1. 物理底座与双机器人契约

### 1.1 线缆离散与接触物理
- **弹性体插件**：基于 MuJoCo 官方 `mujoco.elasticity.cable` 复合体，仿真步长 `timestep = 0.002 s`（500 Hz），`implicitfast` 积分器，椭圆摩擦锥（`cone="elliptic"`, `impratio="20"`, `noslip_iterations="1"`）。
- **固定步距离散（`spacing_020_v1`）**：实现于 `src/panda_cable_grasp/env/cable_discretization.py`。给定目标总长 $L = 0.80 \times s_L$（标称 $L = 0.80\text{ m}$，半径 $r = 0.014\text{ m}$），自动计算节段数 $N = \max(3, \lfloor L / 0.02 + 0.5 \rfloor)$，同时更新 `<composite count="N+1 1 1" size="L">`，并对胶囊端帽体积与关节角阻尼做弧长一致性补偿，确保线密度与分布阻尼不随节段取整漂移。
- **桌面摩擦与夹爪摩擦物理分离**：
  - 线缆几何体默认摩擦为 `2.0 0.08 0.01`（用于**夹爪指垫–线缆**高摩擦稳定抓持）；
  - **桌面–线缆**接触由 `spaced_cable_xml()` 为全部 $0 \le i < N$ 动态重建显式 `<pair geom1="table" geom2="cableG{i}" friction="0.12 0.12 0.003 0.0001 0.0001"/>`，彻底消除变长线缆（$N > 40$）尾部回退到默认高摩擦的跳变问题；
  - 所有 OOD 场景均强制校验 `cable_density_scale == 1.0` 且 `cable_friction_scale == 1.0`（见 `env/factory.py`），避免把抓取打滑或质量变化混入长度/刚度/速度泛化。

### 1.2 双机器人几何与基座对齐
- **统一基座世界坐标**：`nero`（默认主本体）与 `panda`（跨本体兼容）在 `enhanced7_continuous_v1` 下基座均定位于世界坐标 `(0.35, 0.0, 0.0) m`，面向统一工作空间扇区 `STATIC_SECTOR`（`env/sector_placement.py`）。
- **基座碰撞一致性**：`assets/mujoco/nero/nero.xml` 中 `base_link` 与非指尖连杆关闭碰撞；`assets/mujoco/panda.xml` 中基座 `link0_c` 同样设为 `contype="0" conaffinity="0"`。经 6 场景双机器人无臂配对验证，Panda 与 NERO 的线缆轨迹逐点一致、零基座碰撞干扰。
- **统一桌面尺寸**：六场景族统一扩大碰撞桌面至 `table_half_size = (1.20, 1.65) m`，避免早启动单程扫掠在桌面边缘跌落。

### 1.3 初始形状库与 0 步预烘焙复位
- `S1`、`S2a`、`S2b` 复用冻结初始形状库（`replay_src_shape_fixed080_collision_v1.npz`，测试集 50 形状 SHA-256 `5752a3c22b414f09be0b112cca838b84a54a9f686a69682dc9305aa1996979c5`；训练集独立 300 形状库）。
- **离线预烘焙与按需缓存**：利用水平桌面下自由根关节平移与绕世界 Z 轴旋转的物理不变性，`python -m panda_cable_grasp.env.bake_initial_shapes SOURCE OUTPUT --workers 4` 将每条形状自由沉降后的稳态 `cable_qpos` 写入 NPZ。运行时 `reset()` 直接加载并施加平面变换，**无需现场积分（0 物理子步）**；抽查评测/训练种子的静态节点最大偏移分别为 `0.083 mm` 与 `0.207 mm`（远低于 `0.5 mm` 门槛）。遇到未烘焙旧库时，首次访问该素材项自动用无臂模型沉降一次并落盘缓存。

---

## 2. 六个核心 ID 场景定义与实测运动指纹

注册定义位于 `src/panda_cable_grasp/scenarios/registry.py`（`CORE_SCENARIO_NAMES`）。

### 2.1 场景动力学机制

| 编号 | 注册名 | 初始形态 | 运动机制与参数 |
|---|---|---|---|
| **S1** | `cable_static_v1` | 复杂形状库 | 无外加驱动，纯静态抓取（兼容复杂静态形状研究） |
| **S2a** | `cable_directed_motion_v1` | 复杂形状库 | L1 单程匀速扫掠（`rigid_level1_single_pass_v2` + `surface_velocity_v1`），标称速度在 `0.19–0.36 m/s` 均匀采样，`t = 0.0 s` 起动并配提前生成位移，确保 `t = 0.80 s` 解锁时实测质心速度 `≥ 95%` 标称速度；质心越过退出线提前终止 |
| **S2b** | `cable_random_motion_v1` | 复杂形状库 | 无外部回放库的参数化平滑 OU 有界随机游走（`bounded_ou_rigid_v1`，实现于 `env/bounded_random_walk.py`，流标识 `0xB00D`，更新周期 `0.02 s`）：平移 $\sigma_v = 0.25\text{ m/s}, \tau_v = 0.22\text{ s}, \tau_{\text{lp},v} = 0.04\text{ s}, v_{\max} = 0.72\text{ m/s}$；偏航 $\sigma_\omega = 2.20\text{ rad/s}, \tau_\omega = 0.20\text{ s}, \tau_{\text{lp},\omega} = 0.05\text{ s}, \omega_{\max} = 3.0\text{ rad/s}$；配合扇区与桌面软回推边界及保形反馈（`rigid_shape_stiffness = 2200`） |
| **S3a** | `cable_periodic_deformation_v1` | 相位匹配正弦初态 | 局部 Z 轴单波弯角 PD 闭环（`SINGLE_WAVE_ANGLE_LOCAL_Z`，`env/two_wave_drive.py`）：目标幅值 `12°`、频率 `0.49 Hz`、初始弯角与 `t = 0` 目标严格对齐，配离地/确认抓取自动卸力的可恢复扇区软围栏 |
| **S3b** | `cable_two_wave_deformation_v1` | 打开初态 | 逆向双波局部 Z 内弯矩（`TWO_WAVE_LOCAL_Z`）：波数 `(1, 2)`、频率 `(0.25, 0.375) Hz`、传播方向 `(1, -1)`、单波幅值 `0.0187 Nm`、随机初相，配与 `S3a` 同源的可恢复扇区软围栏 |
| **S4** | `cable_combined_motion_v1` | 打开初态 | `S2a`（相同 `0.19–0.36 m/s` L1 单程速度区间、`t = 0.0 s` 起动）叠加 `S3b`（`TWO_WAVE_LOCAL_Z` 双波形变） |

### 2.2 NERO 50 种子无臂运动指纹标定表

数据来源：[cable_six_motion_family_calibration_20261130.md](../experiments/scenes/cable_six_motion_family_calibration_20261130.md)（冻结验证种子 `20260804–20260853`，每场景 50 回合，NERO `ready_ctrl`，`enhanced7_continuous_v1`，中位数统计，有效在场按 `≥ 20%` 节点落入扇区累计）：

| 场景 | 节点速度 RMS (m/s) | 速度 P90 (m/s) | 加速度 RMS (m/s²) | 速度自相关 $\tau_v$ (s) | 偏航角速度 RMS (rad/s) | 形状残差 RMS (mm) | 有效在场 (s) | 扇区覆盖 均值/最小 | 桌面出界 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1 静态** | `3.53e-5` | `4.95e-5` | `1.07e-4` | 1.172 | `2.90e-5` | 0.134 | 5.48 | 72.9% / 32.5% | 0/50 |
| **S2a 整体·匀速** | 0.269 | 0.270 | 0.110 | 0.009 | 0.024 | 0.481 | 3.06 | 42.0% / 0.0% | 0/50 |
| **S2b 整体·随机** | 0.266 | 0.426 | 2.343 | 0.211 | 1.020 | 0.544 | 5.48 | 64.9% / 2.5% | 0/50 |
| **S3a 纯形变·周期** | 0.287 | 0.421 | 1.301 | 0.280 | 0.497 | 117.090 | 5.48 | 59.4% / 10.0% | 0/50 |
| **S3b 纯形变·双波** | 0.261 | 0.414 | 2.562 | 0.211 | 1.200 | 167.223 | 5.48 | 74.5% / 20.0% | 0/50 |
| **S4 整体＋形变** | 0.379 | 0.565 | 2.755 | 0.213 | 1.306 | 168.479 | 2.99 | 39.6% / 0.0% | 0/50 |

**关键一致性结论**：
- 单一运动机制四档（`S2a / S2b / S3a / S3b`）节点速度 RMS 落在 `0.261–0.287 m/s`（相对 `S3b` 在 `±10%` 内）；`S4` 复合速度 `0.379 m/s` 接近正交叠加理论值 $\sqrt{0.269^2 + 0.261^2} \approx 0.375\text{ m/s}$。
- `S2b`（无外部库 OU）与 `S3b`（双波）随机性指纹高度一致：速度 RMS 差 `+1.8%`、加速度 RMS 差 `-8.5%`、速度自相关时间 `0.211 s vs 0.211 s`（`+0.1%`）；`S1 / S2a / S2b` 刚性保形残差全部 `< 1.8 mm`（50 种子最大值）。

---

## 3. 六个 S4 OOD 场景定义与离线实测标定

全部 OOD 场景挂载于 `S4`（`cable_combined_motion_v1`），废弃旧版外力场标量与四合一耦合材质缩放，采用 **3 组正交轴（长度 / 柔顺度与刚度 / 综合运动速度）× 高低两档 = 6 个场景**。由于 `S4` 的双波形变是开环内弯矩驱动，不能简单按倍率缩放开环力矩或频率，所有速度与柔顺度工作点均通过 `node151` 无臂物理诊断按**实测运动学输出**反演标定并冻结。

### 3.1 冻结参数与每回合采样规则

每回合由 `ScenarioConfig.sample_for_episode(seed)` 使用确定性随机数流 `np.random.default_rng(int(seed) ^ 0x73A41)` 依次采样长度、刚度与阻尼倍率；所有入口通过 `env/factory.py:build_env_config()` 自动调用，保证跨 CLI 同一 `seed` 展开参数与编译模型 100% 一致。当 `ScenarioConfig.requires_per_episode_model` 为真（长度或刚度区间非退化）时，各评测入口逐回合重建轻量级 MuJoCo 环境，同时复用已加载的策略权重或远程连接；RL 训练期明确禁止混入变拓扑 OOD 场景。

| 注册名 | 长度倍率区间 | 刚度倍率区间 (`bend/twist`) | 阻尼倍率 | L1 平移速度倍率 | 双波力矩 (Nm) | 双波频率 (Hz) |
|---|---|---|---|---:|---:|---|
| **ID `cable_combined_motion_v1`** | `1.0` | `1.0` | `1.0` | `1.00` | `0.0187` | `(0.25, 0.375)` |
| `ood_s4_length_low` | `(0.55, 0.85)` | `(1.0, 1.0)` | `1.0` | `1.00` | `0.0187` | `(0.25, 0.375)` |
| `ood_s4_length_high` | `(1.15, 1.50)` | `(1.0, 1.0)` | `1.0` | `1.00` | `0.0187` | `(0.25, 0.375)` |
| `ood_s4_stiffness_low` | `(1.0, 1.0)` | `(0.20, 0.50)` | `0.50` | `1.00` | `0.0150` | `(0.25, 0.375)` |
| `ood_s4_stiffness_high` | `(1.0, 1.0)` | `(18.0, 25.0)` | `1.0` | `1.00` | `0.0187` | `(0.25, 0.375)` |
| `ood_s4_speed_low` | `(1.0, 1.0)` | `(1.0, 1.0)` | `1.0` | `0.70` | `0.0124` | `(0.25, 0.375)` |
| `ood_s4_speed_high` | `(1.0, 1.0)` | `(1.0, 1.0)` | `1.0` | `1.35` | `0.0250` | `(0.35, 0.525)` |

### 3.2 25 种子配对标定与留出复验实测结果

数据来源：[s4_ood_calibration_20261130.md](../experiments/s4_ood_calibration_20261130.md)（标准 NERO 原基座 `(0.35, 0, 0)`，`ready_ctrl`，25 Hz 采样，有效统计窗口 `[0.80, min(6.30, t_end)]`，保留原始 `S4` 退出线）：

| 场景（25 种子配对） | 节点 `v_rms` (m/s) | P90 (m/s) | 加速度 RMS (m/s²) | 形状残差 (m) | 曲率 (m⁻¹) | `elapsed` 中位 (s) | 扇区在场中位 (s) | 最大离桌 (cm) | 桌面出界 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ID S4** | 0.3652 | 0.5494 | 2.2515 | 0.1698 | 16.630 | 6.274 | 3.08 | 1.59 | 0/25 |
| `ood_s4_length_low` | 0.3069 | 0.4400 | 1.2976 | 0.1206 | 19.815 | 6.284 | 2.88 | 1.57 | 0/25 |
| `ood_s4_length_high` | 0.4258 | 0.6552 | 2.8097 | 0.2230 | 14.319 | 6.274 | 3.08 | 1.60 | 0/25 |
| `ood_s4_stiffness_low` | 0.3860 | 0.5853 | 2.9709 | 0.1697 | 20.133 (`+21.1%`) | 6.300 | 3.00 | 2.28 | 0/25 |
| `ood_s4_stiffness_high` | 0.3299 | 0.4868 | 0.8546 | 0.1413 | 11.659 (`-29.9%`) | 6.282 | 3.12 | 1.59 | 0/25 |
| `ood_s4_speed_low` | 0.2561 | 0.3826 | 0.9023 | 0.1443 | 13.417 | 6.300 | 3.24 | 1.68 | 0/25 |
| `ood_s4_speed_high` | 0.4988 | 0.7546 | 3.8128 | 0.1688 | 16.206 | 4.856 | 2.32 | 1.52 | 0/25 |

- **速度轴独立留出复验（另 25 种子 `2026290200–2026290224`）**：`ID = 0.3795 m/s`，`speed_low = 0.2686 m/s`（**`0.708×`**），`speed_high = 0.5168 m/s`（**`1.362×`**），最高离桌均 `1.50 cm`，桌面出界 `0/25`。
- **物理严谨性说明**：标称线缆 `bend = 2000` 自身弹性力矩仅约 `0.001 Nm`，显著小于外部驱动力矩（`0.0187 Nm`）与关节内阻尼（`0.025`）。因此 `ood_s4_stiffness_high` 将刚度提升至 `18–25×` 以产生真实抗弯回弹（曲率 `-29.9%`，伴随 `-9.7%` 的自然速度下降）；`ood_s4_stiffness_low` 为拉出更大弯折且抑制离桌抬升，采用低刚度（`0.20–0.50×`）联合低内阻尼（`0.50×`）与 `0.015 Nm` 驱动（曲率 `+21.1%`），在论文与分析中应明确记为**高柔顺度联合物理条件**。

---

## 4. 统一执行、预热与评测协议

### 4.1 25 Hz 控制管线（`enhanced7_continuous_v1`）
- **控制步长**：`frame_skip = 20`，每步 `control_dt = 0.04 s`（25 Hz），底层 MuJoCo 推进 20 个 `0.002 s`（500 Hz）物理子步。
- **连续子步护栏**：所有策略（含任务空间适配器 `DynamicVLATaskSpaceAdapter`）均通过 `solve_bounded_full6` 求解并向 `env.step(action, ik_command=...)` 透传 `IKExecutionCommand`，在每个 500 Hz 子步由 `ContinuousExecutionGuard` 与 `TableExecutionGuard` 统一执行关节速度、末端线速度（`0.90 m/s`）、末端角速度（`4.0 rad/s`）与防撞桌投影。
- **RL 25 Hz 缩放对齐**：`translation_delta_scale = 0.036 m`、`yaw_delta_scale = 0.160 rad`（维持与原 50 Hz `0.018 m / 0.080 rad` 完全一致的物理速度上限）。

### 4.2 `0 ~ 0.80 s` 预热与零推理契约
实现于 `src/panda_cable_grasp/evaluation/protocol.py`（`warmup_transitions`）与 `CableGraspEnv.policy_ready`：
- 前 20 个控制步（`t ∈ [0.00, 0.80) s`）：机械臂与手指固定于 `ready_ctrl`，线缆按真实动力学运动进入稳态速度/形变；录制器正常写帧与轨迹；
- **策略零推理**：所有学习策略与远程 VLA 在 `t < 0.80 s` **严格执行 0 次模型推理**。仓内带观测历史队列的 `Visual DP` / `Low-Dim DP` 正常接收预热帧灌入 `obs_horizon`；外部 `DynamicVLA` / `$\pi_{0.5}$` 收集 20 帧 `warmup_observations` 并按握手/接口能力可选交付，不破坏官方原版服务端；
- 从 `t = 0.80 s` 的观测起正式推理并下发控制动作。

### 4.3 成功判定与核心指标
- **唯一事实源**：所有方法共享 `CableGraspEnv` 物理纯摩擦夹持抬升成功判定与 `evaluation/protocol.py:episode_outcome()`，统一以环境返回 `terminated` / `ever_success` 及 `termination_reason == "success"` 为准。
- **标准评测指标**（`evaluation/benchmark.py` 输出于 `episodes.csv` / `summary.json`）：
  - **SR（Task Success Rate）**：总任务成功率；
  - **OSSR（One-Shot Success Rate）**：首次闭合尝试即成功的比例（抑制“多次盲试”红利）；
  - **Time-to-Grasp**：从回合开始至首次确认抓持的耗时（s）；
  - **Failure Taxonomy**（`evaluation/failure_taxonomy.py`）：失败归因分类与脱手记录（`grasp_break_history`）。
- **固定评测种子隔离**：正式验证/测试使用冻结种子 `20260804–20260853`（50 种子/场景）；所有训练与示范采集种子必须与之严格隔离。
