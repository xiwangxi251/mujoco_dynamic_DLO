# 增强7 IK 内加速度软约束

> 本实现现归入 `enhanced7_continuous_v1`（默认）。原增强6名称保留旧底层行为，详见[版本选择](controller_profiles.md)。

新建、未指定历史参考配置的增强7 PPO 训练默认关闭加速度限制总开关和
`ik_acceleration_constraints_enabled`。显式使用
`--arm-acceleration-limits --ik-acceleration-constraints` 可恢复软约束，
其模式仍为 `ik_acceleration_constraint_mode=soft`。
普通任务、指定点任务及 Panda/NERO 的新训练使用同一默认解析。
该默认需要已开启关节速度及公共加速度限制；显式关闭对应执行限制时不会自动开启 IK 约束。

求解变量仍是关节目标命令速度：

```
u = (q_target - previous_target) / dt
a_command = (u - previous_command_velocity) / dt
v_servo = (q_target - q_actual) / target_horizon
```

IK 继续最小化原有 `||J v_servo - desired_twist||²` 和 ready 姿态偏好，并增加：

```
weight * sum(max(abs(a_command[i]) / acceleration_limit[i] - 1, 0) ** 2)
```

权重 `ik_acceleration_soft_weight` 默认 `1.0`，必须为有限正数。未超限时罚项为零；
超限允许但有代价。按各关节标称加速度归一化，权重及模式随训练配置保存。
软惩罚不修改奖励函数，也不直接约束 MuJoCo 的实际 `qacc`。

软模式保留关节位置、关节命令速度及末端命令线速度/角速度的硬边界。
加速度硬区间以及由该硬加速度推导的制动速度硬边界在软模式中不再使用。
历史 `hard` 模式保留这些边界，历史无 IK 加速度约束模式也仍可恢复。

第四步 `_limit_robot_action` 接收第三步传下来的 `IKExecutionCommand`，包含目标、
上一拍目标/速度、本拍指令速度、预测末端指令速度和控制周期。第四步检查历史一致性、
目标与指令速度一致性、关节位置/速度及末端速度硬边界，不重新计算雅可比速度，也不再
对合法的机械臂目标做加速度硬限幅或重复速度/位置裁剪。检查失败抛出明确异常，物理时间
和目标历史均不前进；不在此处重新求解或悄悄裁剪。

第四步仍限制夹爪开合速度、维持启动等待，并保存本拍目标和第三步提供的速度，供下一拍
加速度约束及诊断使用。`arm_command_execution_mode=ik_checked` 标记该路径；
`motion_limit_flags` 只记录第四步实际介入的限幅，不将 IK 内软惩罚标成第四步硬限幅。

没有携带协调 IK 结果的路径（直接关节控制、未开启 IK 内加速度约束、历史控制器）
继续使用原公共限幅，标记为 `common_limiter`。启动等待期间以及显式开启原通用几何
过滤器时也沿用公共路径；可选旧版手指目标投影若改动了 IK 目标，会清除对应结果并回到
公共路径。新训练默认使用的 500 Hz `TableExecutionGuard` 不受影响，仍在每个物理子步
根据实际状态修正即将下发的目标。第三步的软限制因此不再被第四步硬加速度限幅覆盖，
但不代表实际关节加速度必然受控，或第五步不会改动目标。

训练/评估参数：

```
--ik-acceleration-constraints / --no-ik-acceleration-constraints
--ik-acceleration-constraint-mode soft|hard
--ik-acceleration-soft-weight 1.0
```

新训练开关默认关闭，显式启用时默认采用 soft。参考文件及 checkpoint 缺少开关时按历史默认关闭；
保存开关为 true、缺少模式时恢复 hard。显式 CLI 优先于参考文件及保存配置。
底层 `RLConfig` 的裸开关默认保留 false，以支持直接构造历史控制器；新训练默认由
`configure_target_training_defaults` 解析，并通过实际 worker 配置记录。

状态信息增加有效模式、权重和 `ik_acceleration_excess_ratio`。
后者是第三步输出命令相对于标称加速度的最大超额比例，不是实际关节加速度。

## 数值求解失败处理

软模式对求解器返回的候选解独立检查有限值、关节位置/命令速度和末端命令速度硬边界。
正常收敛且验证通过时沿用原结果。未收敛但候选解可行、目标函数不劣于经过验证的初始解时，
允许接受该迭代点，并记录 `accepted_feasible_iterate`，不将状态码误认为无解证明。
无效候选解会触发一次从另一确定性初值开始的 SLSQP 重试，目标函数及硬边界保持相同。
两次均未得到可接受结果时，只允许使用重新验证过的可行初始命令，记录
`verified_start_fallback`；该命令仍经过当前雅可比的末端限速检查，不能直接沿用旧目标。

若连可行备用命令也不存在，求解器仍抛出含输入快照的专用 `IKSolveError`，但 PPO 环境
将其转换为 `reference_repair` 并请求连续执行层制动，继续物理和当前回合。只有历史目标
确实越界时才显式重建其历史基准，保留修复前后数值；正常历史及执行层连续参考不重置。
这不是原 IK 硬约束已满足的声明。奖励和成功判定继续照常计算，不新增失败惩罚，
不因有限状态下的该类求解失败返回截断。程序错误、配置错误和非有限状态仍明确报错，
不使用通用异常捕获掩盖它们。

每步 info 包含 `ik_solver_diagnostics`；回合日志 `monitor.csv` 额外保留
`control_failure`、`ik_solver_recoveries`、`ik_solver_last_recovery_json` 和
`control_failure_diagnostics_json`。不可恢复诊断含求解输入、模型状态、动作和仿真时间，
恢复计数覆盖整回合，最近一次恢复诊断不会被后续正常求解清除。reset 清除这些回合状态。
`control_failure` 保留兼容字段，不再用它标记可继续的恢复回合；恢复过的回合仍按真实任务
结果计成败。训练/测试的单独统计和视频事件标注见 [控制恢复报告](control_recovery.md)。

定向验证：`tests/integration/test_ik_execution_entry.py`、
`tests/unit/test_arm_acceleration_option.py`、`tests/unit/test_soft_ik_acceleration.py`、
`tests/integration/test_ik_acceleration_option.py` 和
`tests/unit/test_full6_acceleration_coordination.py`。
覆盖协调 IK 目标原样接受且第四步不再计算雅可比速度、软加速度超额穿过第四步、
硬边界及历史异常拒绝、夹爪/等待/重置、旧控制路径、新旧配置恢复，以及 Panda/NERO
的真实物理短步与 500 Hz 桌面保护调用。

本次第四步修改的定向检查共 72 项通过（12.21 秒），日志位于工作区
`outputs/tmp/ppo-yaw-action-decoder-20261024/fourth-entry.log`；未运行完整测试套件或训练。
