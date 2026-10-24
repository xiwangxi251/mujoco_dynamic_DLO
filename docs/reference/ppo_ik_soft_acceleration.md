# 增强6 IK 内加速度软约束

本次修改限定在动作链路第三步。新建、未指定历史参考配置的增强6 PPO 训练默认开启
`ik_acceleration_constraints_enabled`，使用 `ik_acceleration_constraint_mode=soft`。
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

第四步 `_limit_robot_action` 未修改，原公共硬加速度限幅仍然开启。因此，第三步允许的
超额在第四步仍可能被压回。本次不宣称最终执行加速度已变软，也不宣称真实运动不碰限位。

训练/评估参数：

```
--ik-acceleration-constraints / --no-ik-acceleration-constraints
--ik-acceleration-constraint-mode soft|hard
--ik-acceleration-soft-weight 1.0
```

新训练命令行默认采用 soft。参考文件及 checkpoint 缺少开关时按历史默认关闭；
保存开关为 true、缺少模式时恢复 hard。显式 CLI 优先于参考文件及保存配置。
底层 `RLConfig` 的裸开关默认保留 false，以支持直接构造历史控制器；新训练默认由
`configure_target_training_defaults` 解析，并通过实际 worker 配置记录。

状态信息增加有效模式、权重和 `ik_acceleration_excess_ratio`。
后者是第三步输出命令相对于标称加速度的最大超额比例，不是第四步输出或实际关节加速度。

定向验证：`tests/unit/test_soft_ik_acceleration.py`、
`tests/integration/test_ik_acceleration_option.py` 和
`tests/unit/test_full6_acceleration_coordination.py`。
结果：57 项通过；覆盖冲突时允许加速度超限、硬位置/速度保持、惩罚权重、新旧配置恢复、
关闭开关及 Panda/NERO 的真实物理短回合。日志：
工作区 `outputs/tmp/ppo-yaw-action-decoder-20261024/soft-ik.log`。
