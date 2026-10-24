# PPO 动作增量与当拍 yaw 解码

> 本实现现归入 `enhanced7_continuous_v1`（默认）。原增强6名称保留旧底层行为，详见[版本选择](controller_profiles.md)。

本约定描述 `fix/ppo-yaw-action-decoder-20261024` 中的动作解码实现，基于 `dev@0a63e52`。
最终执行加速度包络由独立配置及实现负责。

新建 PPO 的 `RLConfig` 默认值：

| 字段 | 默认值 | 含义 |
|---|---|---|
| `translation_delta_scale` | `0.018` | 每个控制周期三维位移请求的范数上限，m |
| `yaw_delta_scale` | `0.080` | 每个控制周期 yaw 请求的转角尺度，rad |
| `yaw_control_mode` | `instantaneous` | 垂直向下模式按当拍增量 / 周期解码 yaw |

在 20 ms 周期、1×配置下，动作满幅对应平移请求 0.9 m/s、yaw 请求 4 rad/s。
位移仍从当前实际 TCP 位置起算，进入 IK 前仍受已有动作工作区约束。
这两个参数扩大动作映射范围；没有修改已有增强6速度上限、关节能力、PD、物理或奖励。

新垂直向下模式每拍从实际工具接近轴到世界向下方向求最短倾斜纠正，增益为 50 s⁻¹。
历史累加模式与其它姿态控制入口继续使用原增强6的增益 10。
角速度请求为倾斜纠正加世界 Z 轴的 `action[3] * yaw_delta_scale / control_dt`，
总角速度仍按原配置限幅。零 yaw 不会追赶历史朝向；反向 yaw 无需消除历史目标。
工具受扰后仍纠正倾斜，但不恢复此前的绝对 yaw。限幅、IK、伺服和接触仍决定实际运动，
输入归零不意味着实际运动瞬间停止。

`yaw_control_mode` 只选择垂直向下接口的 yaw 解码；原 `task_space` 和 `joint_target`
动作参数化保持各自实现。新垂直向下接口标记为
`baseline_v7_vertical_down_instantaneous_yaw`；历史累加模式保持
`baseline_v6_task_space_vertical_down`。训练、评估和 warm-start 使用有效配置核对接口。

标准续训和评估入口恢复 checkpoint 旁的 `training_config.json`。历史配置缺少新字段时，
恢复 `yaw_control_mode=accumulated_target`；缺少尺度时恢复 `0.010` / `0.020`。
保存了新字段的配置原样恢复。历史或部分参考配置同样保留旧解码，若希望通过参考文件
选择新行为，应显式写入上述三个字段。不得将旧权重静默换为新的动作含义。

速度课程对新模式使用 `0.018 × s` / `0.080 × s`，历史累加模式继续使用
`0.010 × s` / `0.020 × s`。普通入口单独修改执行速度倍率仍不自动重写动作尺度；
具体运行以保存的 `rl_config` 和 worker 配置审计为准。

验证入口：`tests/integration/test_instantaneous_yaw.py` 覆盖 Panda/NERO 的无历史
yaw 请求、归零及反向、动作范围、倾斜纠正、旧配置恢复、新配置回读及真实物理短回合。
全套验证日志保存在工作区 `outputs/tmp/ppo-yaw-action-decoder-20261024/`。
