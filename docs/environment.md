# 线缆环境

`CableGraspEnv` 从仓库的 MuJoCo XML 编译单根线缆，Panda 和 NERO 共用已标定的任务坐标系。线缆以 0.02 m 步距离散。整体运动使用桌面支撑速度反馈，随机场景叠加带软边界的有界随机游走。纯形变场景使用局部弯角反馈或双波力矩。

正式场景通过 `scenarios.registry.get_scenario()` 读取。初始形状库的目录通过 `EnvConfig.initial_shape_bank_dir` 传入。环境记录实际支撑节点、初态来源种子、弯曲力矩和抓取状态，供 `evaluation.motion_diagnostics` 和评测器使用。
