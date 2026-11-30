# 执行管线

公共配置 `enhanced7_continuous_v1` 使用 500 Hz MuJoCo 物理更新和 50 Hz 策略控制。速度上限由机器人关节和任务空间共同约束。NERO 使用 `reference_v1` PD 增益，Panda 使用原生 PD 增益。连续执行保护在物理子步投影目标。
