# 基线方法、评测公平性与示范采集指南

本文档说明 `release/benchmark-v2-slim` 正式收录的 **7 类基线方法** 的输入输出契约、跨方法公平性边界、统一评测与延迟消融流程、策略无关的通用示范数据采集链，以及基于 `BasePolicy` 扩展新策略的方法。

---

## 1. 七大基线方法输入 / 输出与公平性对照表

所有基线共享相同的底层环境构建（`env/factory.py:build_env_config()`）、**25 Hz 控制频率（`frame_skip = 20`）**、**`enhanced7_continuous_v1` 连续子步护栏**、**`0 ~ 0.80 s` 预热零推理协议**，以及 **同步零延迟** 主表评测口径。

| 方法 | 所属阵营 | 核心输入观测 | 相机与分辨率 | 动作空间与后处理 | 底层 IK / 执行护栏 | 统一评测 `--methods` 标识 |
|---|---|---|---|---|---|---|
| **1. `Scripted`** | 特权规则基线 | 全节点真值位置/速度、接触与抓取状态 | 无 | 末端轨迹跟踪 + 状态机夹爪开关 | `enhanced7_continuous_v1` + `IKExecutionCommand` | `scripted` |
| **2. `PPO-State`** | 特权状态 RL | 14 点弧长重采样位置与速度（相对 TCP）+ 关节角/速 + 夹爪开度（99D） | 无 | 5D 竖直向下增量（`dx,dy,dz,dyaw,grip`），双阈值滞回夹爪（`-0.35/+0.35`） | `solve_bounded_full6` + `IKExecutionCommand` + 精确多面体工作空间 | `ppo`（自动识别状态模型） |
| **3. `PPO-PC`** | 3D 点云 RL | 384 点 RGB-D 局部点云（单全局相机 HSV 分割反投影）+ 本体状态 | 单全局深度相机 `opst_cam`（`480×360`，默认每步刷图 `camera_update_steps=1`、`sensor_delay_steps=0`） | 5D 竖直向下增量 + 双阈值滞回夹爪 | 同 `PPO-State` | `ppo`（自动识别点云模型） |
| **4. `Visual DP`** | 2D 视觉 IL | 双相机 RGB 历史（`obs_horizon=2`）+ 6D 末端位姿（`ee_xyz_euler`） | 双目 `opst_cam + wrist_cam`，默认 **`160×120`**（裁切 `160×120`） | 7D/8D 全 6-DOF 动作块（`pred=16, act=8`） | `DynamicVLATaskSpaceAdapter`（统一走 `enhanced7` + `IKExecutionCommand`） | `diffusion_policy` |
| **5. `Low-Dim DP`** | 特权低维 IL | 16 个 DLO 关键点相对位置 + 相对目标 + 末端位姿（58D，`obs_horizon` 历史） | 无 | 7D/8D 全 6-DOF 动作块（按实际编译模型计算夹爪阈值） | 同 `Visual DP` | `lowdim_diffusion_policy` |
| **6. `DynamicVLA`** | 动态 VLA | 双相机 RGB + 6D `ee_xyz_euler` + 文本指令（可选接收 20 帧预热历史） | 双目 `opst_cam + wrist_cam`（`480×360`） | 8D 全 6-DOF 绝对位姿（`xyz+quat_wxyz+grip`）+ chunk | 同 `Visual DP` | `dynamicvla` |
| **7. `$\pi_{0.5}$`** | 通用 VLA | 双相机 RGB + 6D `ee_xyz_euler` + 文本指令（原生单帧，支持可选 `observe_history`） | 双目 `opst_cam + wrist_cam`（`480×360`） | 7D 全 6-DOF 绝对位姿（`xyz+euler+grip`）+ chunk | 同 `Visual DP` | `pi05` |

### 跨方法公平性边界说明
- **已完全拉齐的非方法杂音**：
  1. **统一 25 Hz 频率与执行护栏**：消除以往 RL 跑 50 Hz 而 DP/VLA 跑 25 Hz 的带宽不公平；`DynamicVLATaskSpaceAdapter` 移除 NERO/Panda 分叉与旧 IK 回退，双机器人均走 `enhanced7` `solve_bounded_full6` 并透传 `IKExecutionCommand`，工作空间外扩至 `workspace_x=(0.20, 0.91)` 以覆盖新扇区。
  2. **消除 `PPO-PC` 额外降频与延迟惩罚**：将历史默认的 `camera_update_steps=5, sensor_delay_steps=3` 修正为 `1` 和 `0`，与其余方法保持一致的 25 Hz 同步零延迟主表条件。
  3. **消除 `Visual DP` 过低分辨率瓶颈**：将默认输入由 `84×84 → 76×76` 提升至 `160×120`，避免 28 mm 细缆在图像中仅占 1–2 像素。
  4. **统一 OOD 采样与成功判定**：全部入口统一调用 `build_env_config()` 与 `episode_outcome()`。
- **有意识保留的范式固有差异**：保留 `PPO` 的 5D 竖直向下增量动作空间，以及 `DynamicVLA` / `$\pi_{0.5}$` 官方预训练权重绑定的 6-DOF 位姿、6D 本体状态与单阈值夹爪契约，不破坏官方预训练接口。

---

## 2. 统一批量评测与决策延迟消融

统一评测入口为 `panda-cable-benchmark`（`src/panda_cable_grasp/evaluation/benchmark.py`）：

- **场景选择**：`--suite core`（6 ID）、`--suite ood`（6 `S4` OOD）、`--suite all` / `--suite paper`（全部 12 场景），或 `--scenarios <name...>` / `--scene-family cable_motion_v1`。
- **默认录档规范**：默认录制全局视角原生高清视频（1280×960 H.264、50 fps、GOP 12、无 B 帧）与完整 `FULLPHYSICS` 轨迹（`--recording` 默认开启）；仅当显式传入 `--record-wrist` 时额外录腕部相机。
- **统一决策延迟消融**：使用 `--decision-delay-steps K`（默认 `0`）可对**任意方法**施加等量的 `K × 40 ms` 决策延迟（例如 `K = 0, 1, 2, 3` 对应 `0 / 40 / 80 / 120 ms`），在同一把尺子上对比各方法面对真实推理延迟时的退化曲线：
  ```bash
  panda-cable-benchmark \
    --methods diffusion_policy --diffusion-policy-model /path/to/dp.pt \
    --suite core --episodes 50 --seed 20260804 \
    --decision-delay-steps 2 \
    --output outputs/ablation_delay_80ms
  ```
- **远程 VLA 接入参数**：
  - `DynamicVLA`：`--methods dynamicvla --dynamicvla-host 127.0.0.1 --dynamicvla-observation-port 5555 --dynamicvla-action-port 5556 --execute-steps 1`；
  - OpenPI `$\pi_{0.5}$`：`--methods pi05 --policy-host 127.0.0.1 --policy-port 8000 --execute-steps 1 --instruction "Grasp and lift the blue cable."`。
- **并发加速**：支持 `--scenario-workers` 与 `--envs-per-scenario` 按场景/回合分进程并行评测。

---

## 3. 通用示范数据采集与多格式训练链路

原 `expert/`（`FormulaInterceptExpert` / `ShadowCableRollout`）已退役，替换为策略无关的通用采集器 `src/panda_cable_grasp/dataset/collect.py`（CLI：`panda-cable-collect`）。

### 3.1 采集协议与断点续采
- **与评测 100% 同协议**：通过 `build_env_config()` 构造 25 Hz / `enhanced7` / `0.80 s` 预热 / 中点目标（`target_selection="middle"`）环境。
- **支持任意教师策略**：内置 `POLICY_FACTORIES = {"scripted": _scripted, "ppo": _ppo}`（`ppo` 自动兼容 `PPO-State` 与 `PPO-PC` checkpoint）；可扩展注册新教师策略。
- **安全续采与成功筛选**：
  - 每次尝试落盘 `episodes/<scenario>_seed_<seed>/`（含 `model.mjb`、`opst.mp4`、`wrist.mp4`、`episode_<seed>.npz`、`result.json`）；
  - 顶层 `manifest.json` 汇总全部尝试与成功计数；失败回合保留作诊断，训练数据索引（`dataset/index.py`）与格式转换器**自动仅筛选 `success == true` 的回合**；
  - 同目录重跑时校验 `(scenario, seed, policy, robot, model_sha256)` 身份一致并直接复用已完成尝试，中断残留目录移入 `interrupted/` 避免脏数据。

```bash
# 示例：用训练好的 NERO PPO-State 在 S3b 采集 50 条成功示范
panda-cable-collect \
  --policy ppo --model /path/to/ppo_state.zip \
  --scenario cable_two_wave_deformation_v1 --robot nero \
  --initial-shape-bank-dir /path/to/train_banks \
  --seed 20280804 --successes 50 --max-attempts 200 --workers 4 \
  --output outputs/demos/s3b_ppo
```

### 3.2 四套下游训练格式直接对接

同一批 `panda-cable-collect` 产出的示范目录可直接供全部 4 类模仿/VLA 基线消费（确保数据同源）：

1. **Visual Diffusion Policy**：
   ```bash
   panda-cable-diffusion-train --dataset outputs/demos/s3b_ppo --output outputs/train_dp_rgb
   ```
2. **Low-Dim Diffusion Policy**（自动根据编译模型计算夹爪开合阈值，兼容 NERO 与 Panda）：
   ```bash
   panda-cable-lowdim-diffusion-train --dataset outputs/demos/s3b_ppo --output outputs/train_dp_lowdim
   ```
3. **DynamicVLA 与 OpenPI `$\pi_{0.5}$`（统一 25 Hz LeRobot v2.1）**：
   ```bash
   panda-cable-dataset-convert outputs/demos/s3b_ppo \
     --output outputs/lerobot_s3b --target-fps 25
   panda-cable-dataset-check \
     --dynamicvla-root /path/to/DynamicVLA --dataset outputs/lerobot_s3b
   ```
   > 转换清单会显式记录动作标签来源（如经正运动学由 `requested_actions` 计算时记为 `fk_joint_target_fallback`），便于数据溯源。

---

## 4. 接入新策略指南（例如替换新版规则方法）

基准在 `src/panda_cable_grasp/policies/base.py` 提供了极简可插拔协议 `BasePolicy`：

```python
@runtime_checkable
class BasePolicy(Protocol):
    @property
    def finished(self) -> bool: ...
    def reset(self) -> None: ...
    def action(self) -> np.ndarray: ...
    def policy_info(self) -> dict: ...
```

接入一个新规则或学习策略只需 3 步：
1. 实现满足 `BasePolicy` 的类：在 `reset()` 初始化内部状态，在 `action()` 中返回 `(8,)` 的执行器目标（如需透传 `IKExecutionCommand`，通过属性提供给 `env.step(action, ik_command=...)`），在 `policy_info()` 中返回可选诊断字段（如 `selected_target_body_id`、`phase`）；
2. **遵循预热契约**：在 `not env.policy_ready`（`t < 0.80 s`）期间仅更新观测缓存并返回 `env.ready_ctrl`；
3. 按需将其挂入 `evaluation/benchmark.py`（统一评测）与 `dataset/collect.py:POLICY_FACTORIES`（如需作为示范采集教师），即可自动获得全部 12 场景、OOD 逐回合采样、双机器人支持、延迟消融与规范录档能力。

### 4.1 `rule_v2`：选点、时机与执行器

`rule_v2` 是单独的特权规则策略，原 `scripted` 保留为独立对照。三档通过
`--rule-mode` 显式选择：`mid_immediate`（中点、立即下探）、`geom_immediate`
（几何选点、立即下探）和 `geom_timing`（几何选点、净空与切向角速度择时）。
策略使用 `TRACK → DESCEND → CLOSE → LIFT → RECOVER` 五阶段、以秒计时，
经 PPO 同源 5D 竖直向下解码和 `enhanced7_continuous_v1` 执行。预热时只缓存
观测并返回 ready 控制；择时从工作区首次进入开始，条件未满足时 2 秒兜底。
环境公共成功判据保持不变；额外的恒等成功过滤器仅启用独立线缆段的实际夹持记录。

```bash
panda-cable-benchmark \
  --methods rule_v2 --rule-mode geom_timing --suite all --robot nero \
  --episodes 50 --seed 20260804 --initial-shape-bank-dir /path/to/baked_eval_bank \
  --initial-shape-seed-fallback error --output outputs/eval_rule_v2

panda-cable-collect \
  --policy rule_v2 --rule-mode geom_immediate --robot nero \
  --scenario cable_two_wave_deformation_v1 --seed 20280804 \
  --successes 50 --max-attempts 200 --output outputs/demos/rule_v2
```

录制轨迹按控制步保存策略目标体和坐标、目标变更计数、阶段、时机决策、
5D 策略动作、执行动作以及独立确认夹持的节点掩码和坐标；决策与夹持观测
分别附有时间戳。预热期的中点是初始策略目标，不应把环境中点字段当作之后
的动态策略目标。`rule_v2` 当前拒绝非零 `--decision-delay-steps`；不要把
其同步评测结果当作延迟消融结果。示范采集器保留既有双相机训练数据契约。
