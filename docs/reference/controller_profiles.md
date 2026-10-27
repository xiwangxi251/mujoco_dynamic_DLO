# 控制器版本与默认选择

现在推荐使用[完整控制线路](control_pipeline.md)的 `--control-pipeline` 选择全流程。
本文的 `controller_profile` 保留为底层版本字段与旧命令兼容入口。

新建环境、共享命令行入口及 NERO/Panda PPO 新训练默认使用
`enhanced7_continuous_v1`。`--controller-profile enhanced6_bounded_dls_v1`
保留合入前 dev 的增强6底层行为，`--controller-profile legacy` 保留更早的控制器。
PPO 的 `--execution-profile legacy` 同时恢复历史机器人、动作和保护组合。

| 项目 | enhanced6_bounded_dls_v1 | enhanced7_continuous_v1（默认） |
|---|---|---|
| 新建 PPO 平移/yaw 尺度 | 0.010 m / 0.020 rad | 0.018 m / 0.080 rad |
| 新建竖直向下接口 yaw | 历史姿态目标累加 | 当拍增量 / 20ms，无历史累加 |
| 竖直倾斜纠正 | 原姿态控制增益10 | 当拍实际倾斜误差 ×50 |
| 加速度限制总开关 | 沿用原默认开启 | 默认关闭 |
| 新建 PPO 的 IK 加速度约束 | 默认关闭；显式开启默认 hard | 默认关闭；显式开启采用 soft，超限惩罚权重1 |
| 第四层 | 公共目标限幅 | 协调 IK 结果检查后接受；其他入口仍公共限幅 |
| 第五层 | 历史速度阈值保护及原桌面投影 | 2ms连续参考，联合处理速度与桌面约束 |
| NERO PD | 原 amplified_v1 | reference_v1，对照包原始小数 |
| Panda PD | 原生 | 原生 |

新的底层版本复用原 full6 IK 参数、关节/末端速度和加速度标称值、重力补偿、
力矩上限及物理模型。桌面保护仍由原开关控制，PPO 的 nero/panda 执行组合默认开启。
加速度软约束与连续参考均不保证实际物理加速度硬限幅。

续训、评估从 checkpoint 配置恢复保存的 `controller_profile` 和 RL 动作参数，
不将旧增强6模型自动升级。旧 RL 配置缺少新字段时仍恢复旧尺度、累加解码，
缺少 IK 加速度开关时关闭，历史已启用而缺少模式时使用 hard。
直接传入 RLConfig 的显式动作/约束配置仍受尊重。

使用增强7可通过 `nero_pd_gain_profile='amplified_v1'` 或
`continuous_execution_reference_enabled=False` 做显式对照；这些开关不是新的默认。
运行中切换不同底层版本会改变参考历史含义，因此须重建环境，不在原环境热切换版本。

本聊天修改的实现记录：
[动作解码](ppo_action_decoder.md)、[IK与第四层](ppo_ik_soft_acceleration.md)、
[第五层](continuous_execution_reference.md)、[NERO增益](nero_reference_pd.md)。
