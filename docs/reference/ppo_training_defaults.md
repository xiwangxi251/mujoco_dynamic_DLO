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
```

默认训练从简单静态阶段开始，依据实际训练回合的成功、承载抬升和稳固夹持统计晋级。
fast 前14阶段门槛、窗口及回放规则不变，第15阶段仍按成功率自适应分配七类回合比例。
独立评估环境不会创建，训练结束也不额外评估。`rollout_episodes.csv`、课程状态、
训练指标及 checkpoint 继续记录真实训练数据；这些数据不替代独立测试结果。

启动前 Gymnasium 检查使用与训练 worker 相同的初始课程配置，避免在检查阶段随机
切到尚未开始的课程。七场景后续需要原有 motion bank；本次不生成、替换或下载库。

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

从 checkpoint 旁的 `training_config.json` 恢复已保存的 rollout 开关、普通场景族课程
开关、场景族、晋级profile、评估频率与worker数；显式命令行参数优先。
旧配置没有这些字段时，不主动转换为新的训练回合课程，评估沿用历史100k/4默认值。
恢复的具体阶段、窗口和自适应采样状态仍由现有 checkpoint 课程机制加载。
`--timesteps` 仍表示本次调用额外训练的步数，续训应显式填写剩余预算；本次不改变
累计预算/全局调度的语义，也不自动根据旧checkpoint追加或扣减预算。训练worker默认48，
续训需要其他数量时同样通过 `--workers` 指定。

本说明不表示服务器正在运行的训练会自动更新；历史冻结运行和数据保持原配置。
