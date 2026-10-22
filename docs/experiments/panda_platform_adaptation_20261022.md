# Panda 增强执行栈适配与验证（2026-10-22）

本次是训练代码的工程适配与有限验证。目标是支持相同任务在 Panda 上从零训练，
后续既能检查方法对机器人/夹爪的依赖，也能观察姿态执行差异。本次结果不代表
Panda 训练成功率或可达性优于 NERO，没有启动正式 Panda 20M 训练。

## 源码与入口

- 基线：dev `312bb2323d2287670559c39902410d7644e2a973`。
- 分支：`experiment/panda-platform-adaptation-20261022`，独立工作树。
- 新训练可使用 `panda-cable-rl-train --execution-profile panda` 或 `--robot panda`。
  默认机器人仍为 NERO，旧 Panda 使用 `--execution-profile legacy`。
- 151 正在运行的 NERO 训练及冻结源码未修改，本次小规模 PPO 验证在本地执行。

## 修改

1. Panda 增强执行栈的基座为世界 `(0.35, 0, 0)` m，与 NERO 一致；准备 TCP
   约 `(0.70, 0, 0.25)` m，接近方向向下，闭合轴沿 +Y。准备关节角经离线 FK/IK
   标定后固定，不在 reset 中求解或运行时调整物理状态。legacy Panda 原布局保留。
2. 共用 full6 bounded DLS 和 20 ms 控制周期，按机器人局部接近/闭合轴构造世界目标，
   修复原旋转矩阵对 NERO 局部坐标轴的假定。TCP Jacobian、夹爪控制和接触几何
   使用各机器人定义。Panda 的七个执行器由 joint transmission 解析，避免名称假定。
3. Panda 保留原 PD、阻尼、关节范围、速度和力矩限值；不乘 NERO 的专用增益倍率。
   增强栈提供相应机器人模型的有界重力补偿，普通新训练默认启用关节目标加速度限制。
4. Panda 桌面保护覆盖 link7、hand、双指，共 4 个碰撞 mesh 和 10 个指垫 box；
   保留 NERO 原网格覆盖。保护不覆盖下臂，也不是全臂安全保证。
5. Panda 接入相同 99D/5D、七场景、fast 训练回合课程、末阶段自适应、TCP 扇区棱柱
   约束和默认预算。奖励、线缆物理、场景轨迹和成功条件不变。
6. 跨机器人读取旧回放库时，解析源模型 ID 的材料节点名称，逐项核对名称、顺序、
   数量和时间步；不以“数量相同”代替身份校验，不修改库文件或重采样轨迹。
7. 添加末端姿态/位置误差、IK 两类残差、关节余量和保护/限加速度诊断。
   位置误差相对本次增量动作目标，IK 残差相对求解请求；均不能单独证明不可达。
   布局版本、基座、准备关节角和局部轴写入配置、worker 审计和评估清单。

## 验证记录

主要测试集：105 项通过，覆盖新增 Panda 用例、enhanced6、训练默认值、动作工作区、
加速度、ready 动作冻结、配置恢复及 NERO 回归。测试入口包括：

```text
tests/integration/test_panda_shared_execution.py
tests/unit/test_enhanced6_bounded_control.py
tests/integration/test_target_ppo_defaults.py
tests/integration/test_ordinary_action_workspace.py
tests/integration/test_training_gate_defaults.py
tests/integration/test_acceleration_default.py
tests/unit/test_arm_acceleration_option.py
tests/integration/test_resume_environment.py
tests/integration/test_resume_rl_config.py
tests/integration/test_ppo_ready_gripper.py
```

回放库补充回归 `test_replay_bank.py`、`test_rigid_replay_env.py`：54 项通过，另有
32 个子用例通过。两组共 159 个独立测试用例；最后补充的配置拒绝路径与 Panda
双 worker 保存/续训检查另行重跑通过，不重复计入总数。

七场景各使用 seed 20260804 reset 并实际执行 55 个控制步：前 41 步验证 0.82 秒
全动作冻结及夹爪张开，之后验证动作恢复、输出有限、增强控制和桌面保护有效运行。
这些是执行检查，不是策略性能评估。

实际 spawn 双 worker / async_fixed_quota PPO：从零 512 样本，再从完整模型续训
512 样本至累计 1024；每批每 worker 128 样本、batch 128、epochs 2。两段各完成
至少 8 个完整回合，有有限参数更新、99D/5D 重载推理及诊断 TensorBoard 标签；
独立评估保持关闭。该预算不计入任何服务器的正式 20M 训练。

额外 250 控制步（5 秒）持续向下并短暂偏航的人工指令测试：2500 个物理步，桌面
保护介入 1613 步，投影残差计数为 0；受监控末端最小离桌间隙约 1.152 mm，
未观察到指尖穿桌。此单例不保证所有动作、姿态都不碰撞；保护会改变执行方向，
该单例中 TCP 也出现水平漂移，不能据此宣称定位精度或姿态可达性已全面验证。

复杂初态/回放使用 151 上原始 `replay_src_shape_nominal_v1.npz` 的逐字节副本：
72,114,532 字节，SHA256
`527d95ce8dabf39fa6feba725ef62b6fac45ee729ecb18c0d203e4c0c7f70762`。
验证缓存和日志在本地 C 盘任务目录，未生成新回放库。

本次未评估训练收敛、完整七场景成功率或跨机器人零样本迁移；这些需要另外训练后
按相同场景和种子比较。

## 合入当前 dev 的兼容性验证

2026-10-22 用户明确要求将适配分支合入 dev。集成基线为 `0e65e5e`，包含
`ik_acceleration_constraints_enabled` 和 `lift_only_mode_enabled` 两个默认关闭的选项。
Panda 适配保留这两个默认值，并实际执行了同时启用它们的 60 控制步检查；默认
NERO 选择和历史 Panda legacy 布局继续保留。

集成验证重新覆盖 Panda 基座/准备姿态、局部轴、TCP Jacobian、原生 PD/速度/力矩、
重力补偿和桌面保护，以及七场景各 55 控制步。独立工作树首次缺少回放库导致三个
场景检查报文件不存在；指定上述已校验的 C 盘原始副本后通过，未生成或修改轨迹库。

双 worker 实际 PPO 验证从零 512 样本，再保存、加载、续训至累计 1024 样本，参数有限、
完整回合、执行布局及跟踪诊断均通过；两段均不创建独立评估 worker。新 IK 和 lift-only
开关在两段保存配置中仍为 false，原有关节加速度开关为 true。此本地验证不计入服务器
的正式训练预算；151 NERO 和 152 Panda 正在运行的冻结源码保持原样。
