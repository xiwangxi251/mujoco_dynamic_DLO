# 控制恢复与单独报告

有限状态下的软 IK/增强7最终执行求解失败不再主动截断回合。保持奖励、成功判定、
物理与回合时限；时间到或真实任务成功仍照常结束。配置/程序错误、非有限状态不被掩盖。

## 恢复类别

| 事件 | 含义 | 计数单位 |
|---|---|---|
| `ik_feasible_backup` | 未收敛可行迭代、重试成功或经过验证的可行初值 | 策略步（默认50Hz） |
| `ik_reference_repair` | 原软 IK 无可验证可行命令，交执行层制动；非法历史明确修复 | 策略步 |
| `execution_priority_relaxation` | 原优先级0–3中放宽加速度/速度后得到可行解 | 物理子步（默认500Hz） |
| `execution_braking` | 恢复模式持续制动，等待稳定可行后退出 | 物理子步 |
| `execution_min_violation` | 位置边界保留，纠正速度带最小最大残差；优先保留连续参考可达范围 | 物理子步 |
| `execution_emergency` | 通用求解器失败后的确定性有界梯度恢复，不声称最优 | 物理子步 |

执行恢复不将目标反复设为实际关节角。它保留最终参考，逐步制动；位置边界与连续
参考范围冲突时允许明确放宽，必须报告。桌面速度要求不等于真实碰撞边界，恢复有残差
也不等于实测穿透；本机制不能保证所有条件同时成立或保证无碰撞。

## 输出

训练输出独立的 `control_recovery_episodes.csv` 与 `control_recovery_summary.json`，
终端/TensorBoard 使用 `recovery/*`；`monitor.csv` 也保存每回合恢复字段。
测试 `episodes.csv` 增加同组字段，`run_manifest.json.summary.control_recovery`
及独立CSV/JSON包含同样统计。整体成功率不变，分列正常回合、发生过恢复回合的
样本数和成功率；空分组成功率为 null，不能伪记0。历史CSV无恢复记录不被补写成
“已证实正常”，独立恢复报告只统计实际记录的完成回合。

`control_recovery_ik_steps` 与 `control_recovery_execution_steps` 不可相加解释成步数。
`control_recovery_seconds`、`control_recovery_longest_seconds` 使用两种事件区间的并集，
避免同一20ms策略步与其2ms物理子步重复计时。最大桌面残差字段单位为 **m/s**，
指监测点法向速度约束，不是桌面几何间隙。

逐回合保留 `control_recovery_counts_json`、`control_recovery_events_json`，事件含类别、
原因、起止仿真时间、样本数、放宽项和最大残差。软IK完整恢复诊断另见
`ik_solver_last_recovery_json`。reset 清空回合日志，保存/恢复训练报告保留完成回合统计。

有视频的PPO测试生成 `control_recovery.html`，双视角同步播放和拖动，共用事件时间轴。
时间轴按录制帧的实际仿真时间映射，支持非零起始仿真时刻。视频帧标注恢复/正常状态，
轨迹NPZ和通用 EpisodeRecorder 元数据保存事件；标注只改视频像素，不改真实状态。

## 定向验证

测试已知空交集及可解析 minimax 解、数值异常、连续参考速度/加速度、稳定退出、
NERO/Panda 的真实子步中途冲突、物理继续推进与制动、非法参考修复、spawn worker
不提前结束、真实PPO更新，以及训练/测试CSV/JSON、分组分母、视频/轨迹事件落盘。
这些是有界故障验证，不能作为长训练稳定性或策略任务成功率的评估。
