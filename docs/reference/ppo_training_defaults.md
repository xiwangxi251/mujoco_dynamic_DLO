# 普通 PPO 默认训练模式

普通 PPO 使用默认 NERO、垂直向下任务空间动作、增强控制器和 state 观测从零训练时，
不再需要显式传入下面这组参数：

```text
--timesteps 20000000
--workers 48
--workspace-scene-family cable_x075_v1
--ordinary-family-curriculum
--rollout-ability-curriculum
--rollout-gate-profile fast
--eval-freq 0
--eval-workers 0
--no-arm-acceleration-limits
--lift-only-mode
```

新建普通 `session_height_v1` 训练默认开启 lift-only 模式：成功只按目标线缆的
抬升几何和持续时间判定，不要求抓取分类器确认；相关高度、线缆比例和保持奖励也
使用既有 lift-only 结算规则，抓取引导奖励保留。`--no-lift-only-mode` 可显式关闭。
指定节点和其它普通奖励 profile 不自动开启。续训、评估及显式 RLConfig 参考文件
保留保存值；历史缺失字段仍关闭，不自动转换旧权重的任务定义。

增强7新训练默认关闭关节目标指令加速度限制及 IK 内加速度约束，
同时保留速度限制、500 Hz 连续执行参考、碰桌保护和原 PD 配置。
需要恢复软约束时显式传入 `--arm-acceleration-limits --ik-acceleration-constraints`。
J1～J7 标称值仍为 `[15, 7.5, 10, 12.5, 15, 20, 20] rad/s²`。
速度限制总开关关闭时，加速度限制也不生效。
该限制约束控制周期之间的关节目标速度变化，不等于实际物理关节加速度硬上限；
桌面安全保护保留最终优先权。
续训与评估保留保存的设置，历史配置缺失该字段时保留原控制器行为；
显式参考 RLConfig 中的加速度开关也优先于新训练默认值。

## Panda 平台适配

`--robot panda` 或 `--execution-profile panda` 选择 Panda 的增强执行栈，采用相同的
99D state 观测、5D 平移/世界偏航/夹爪动作、七场景、fast 训练回合课程和默认训练预算。
不传机器人选项仍默认 NERO；`--execution-profile legacy` 保留历史 Panda 执行方式。

增强 Panda 基座与 NERO 相同，为世界 `(0.35, 0, 0)` m；其准备关节姿态单独标定，
TCP 与 NERO 对齐到约 `(0.70, 0, 0.25)` m，接近轴向下、夹爪闭合轴沿世界 +Y。
Panda 的局部接近轴为 +Z、闭合轴为 +Y；竖直目标按机器人局部轴生成，不复制 NERO
的旋转矩阵。历史 legacy Panda 基座和准备姿态保持原定义，避免静默改变旧权重。
`robot_execution_layout` 在训练配置、worker 审计及评估清单中记录布局版本、基座、
准备关节角和局部轴。

两机器人共用带边界的 full6 DLS、20 ms 控制周期、末端速度上限及关节目标加速度限制。
Panda 保留其原有关节范围、关节速度上限、PD、阻尼、力矩限值及夹爪几何和控制范围，
不应用 NERO 专用的增益倍率；增强栈为两者提供对应模型的有界重力补偿。
桌面保护每物理步执行：NERO 原覆盖不变；Panda 覆盖 link7、hand、双指的 4 个碰撞
网格和 10 个指垫 box。此保护不覆盖下臂，也不构成全机械臂碰撞安全保证。

普通 Panda 使用相同的 TCP 扇区棱柱约束；奖励、成功条件、线缆物理和场景定义不变。
姿态/位置跟踪误差、IK 平移/旋转残差、关节范围余量、限加速度及保护介入诊断通过
每步 info 和训练 `control/*` 日志输出。残差不能单独证明目标在几何上不可达。

回放库的材料节点以行索引表示，模型 body ID 会随机器人变化。跨机器人加载旧库时，
根据库声明的源机器人模型解析旧 ID 对应的节点名称，逐项核对目标节点名称与顺序，
并保留节点数和 20 ms 时间步校验；没有可核验身份时拒绝加载。不重写库或修改轨迹。

默认训练从简单静态阶段开始，依据实际训练回合的成功、承载抬升和稳固夹持统计晋级。
fast 前14阶段门槛、窗口及回放规则不变，第15阶段仍按成功率自适应分配七类回合比例。
独立评估环境不会创建，训练结束也不额外评估。`rollout_episodes.csv`、课程状态、
训练指标及 checkpoint 继续记录真实训练数据；这些数据不替代独立测试结果。

启动前 Gymnasium 检查使用与训练 worker 相同的初始课程配置，避免在检查阶段随机
切到尚未开始的课程。七场景后续需要原有 motion bank；本次不生成、替换或下载库。

## Ready 等待期动作

PPO 在场景的机械臂 ready 等待期内保持夹爪张开，等待结束后恢复策略的夹爪控制。
七类默认场景的等待时长为 0.82 秒；没有等待的场景立即响应策略，不额外增加延迟。
等待期的全部策略动作被丢弃，不排队、不累计偏航目标，不计夹爪切换或提前闭合惩罚。
动作幅值、动作变化率惩罚使用全零有效动作，历史动作也记录有效动作；
解锁后只响应当时的动作，恢复正常动作惩罚。线缆运动、回合计时和其它奖励项继续运行。
训练及评估共用此行为，包含普通、速度和未来观测 PPO；旧权重也会使用新执行规则。
`training_config.json`、执行配置及回合 info 记录
`ready_gripper_version=open_during_arm_ready_wait_v1` 及
`ready_action_version=discard_policy_actions_during_arm_ready_wait_v1`；每步 info 另记
`ready_action_wait_active`、`ready_gripper_open_active`、`requested_policy_action`
与 `effective_policy_action`。请求动作保留策略输出，等待期的有效动作全为零。
该修改不回写历史训练或评估结果；新评估需标明执行版本。

## 显式覆盖

- `--no-rollout-ability-curriculum` 可关闭自动训练回合课程，不自动改选七场景。
- 显式 `--training-scenarios`、场景分布、场景族、其他课程或 RL 参考配置不被默认课程替换。
  要在所选七场景族上启用同一课程，可显式加 `--ordinary-family-curriculum --rollout-ability-curriculum`。
- 普通任务未开启独立评估时，默认 `eval_freq=0`、`eval_workers=0`。显式传入正的
  `--eval-freq` 可恢复独立评估，未指定 worker 时使用4个；不再自动启用训练回合课程。
  显式开启 rollout 课程并同时指定正评估频率仍会报冲突。
- 指定节点任务、legacy执行栈、非state观测和显式关闭课程的启动方式不被转换为普通
  七场景课程；指定节点及显式独立评估课程保留原评估默认值。
- 默认训练预算为2000万步，训练worker为48个，可用 `--timesteps`、`--workers` 显式覆盖。
  采样器、奖励、控制与物理参数保持此前定义。

## 续训

续训默认继承 checkpoint 旁 `training_config.json` 内完整的 `rl_config`，
包括速度倍率、动作幅度、奖励系数和开关。优先级为：显式命令行参数 >
显式 `--rl-config-file` 内提供的字段 > checkpoint 的 RLConfig > 缺失字段的默认值。
参考文件可只提供需要修改的字段；未点名的字段继续继承 checkpoint。
`arm_acceleration_limits_enabled`、`arm_velocity_limits_enabled` 和
`arm_velocity_limit_scale` 同样遵循此优先级。文件中明确写出的 `false` 或 `null`
不会被控制管线自动填入的默认值覆盖；只有字段缺失时才补默认值。
例如参考文件写 `"arm_acceleration_limits_enabled": false` 时保持关闭，
显式加 `--arm-acceleration-limits` 才会覆盖为开启。实际生效值写入配置快照，
偏离命名管线的设置仍标记为 `custom`，保存后按实际值恢复。
启动时输出 `resume_rl_config`，列出与保存值的差异和历史配置缺失的字段，
同一记录写入新 `training_config.json` 的 `rl_config_resolution`。
未知字段或无效 RLConfig 会在启动 worker 前报错。旧清单缺失的参数无法还原，
可通过参考文件补齐；奖励名称缺失时仍沿用历史续训的 legacy 回退规则。
这里恢复的是 RL 奖励和动作参数，不会让旧代码的奖励算法随 checkpoint 一同恢复。

环境侧也默认继承保存的回合时限、扰动强度、随机种子、安全开关、观测前端、
训练/评估场景列表与训练权重、课程配置、回放库路径和目标工作区及其开始协议。
显式命令行参数优先；`--no-geometric-safety` 可关闭继承的几何安全开关。
显式改变训练场景/分布/场景族时，不再带入旧场景列表和权重；原有课程兼容性校验继续生效。
单独指定评估场景不会改变训练场景族。目标工作区按保存的哈希恢复内置资源，
回放库不可用时会在创建 worker 前报错，需通过相应路径参数指定原库，不会换用其他库。
停用独立评估时，不要求未使用的评估库必须可用。
启动时另输出 `resume_environment`，并将环境参数、差异和缺失字段写入
`environment_config_resolution`；旧清单没有记录的字段沿用原有默认行为并列为缺失。

从 checkpoint 旁的 `training_config.json` 恢复已保存的 rollout 开关、普通场景族课程
开关、场景族、晋级profile、评估频率与worker数；显式命令行参数优先。
旧配置没有这些字段时，不主动转换为新的训练回合课程，评估沿用历史100k/4默认值。
恢复的具体阶段、窗口和自适应采样状态仍由现有 checkpoint 课程机制加载。
`--timesteps` 仍表示本次调用额外训练的步数，续训应显式填写剩余预算；本次不改变
累计预算/全局调度的语义，也不自动根据旧checkpoint追加或扣减预算。训练worker默认48，
续训需要其他数量时同样通过 `--workers` 指定。

本说明不表示服务器正在运行的训练会自动更新；历史冻结运行和数据保持原配置。
