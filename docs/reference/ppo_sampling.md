# PPO 采样后端

`panda-cable-rl-train` 默认使用 `--sampler async_fixed_quota`。多个训练
worker 根据各自完成状态继续推进，完整批次每个 worker 仍贡献 `--n-steps`
条 transition。例如48个worker、n_steps=1024，每次优化前仍收集49152条。
先完成配额的worker等待剩余worker；不会用快worker的额外样本替代慢worker。
每一步的同步屏障被去掉，完整批次末尾的同步保留。

```powershell
# 默认固定配额异步
panda-cable-rl-train --workers 48 --n-steps 1024

# 显式恢复原同步采样
panda-cable-rl-train --workers 48 --n-steps 1024 --sampler sync
```

只有一个worker时使用原DummyVecEnv同步路径，配置中记录实际选择。
采样器不修改动作接口、奖励、物理、观测、工作区、成功标准或网络结构。
随机动作生成顺序随worker就绪顺序改变，因此相同seed不保证复现同步轨迹。
是否加速取决于worker耗时差异和推理/通信开销，尚无当前dev普通PPO的加速倍数。

## 数据和更新

- 整批使用同一策略，所有派出的动作收回后才优化；各worker最多一个在途动作。
- GAE沿每个worker自己的时间链计算，终止切断，timeout使用terminal observation
  bootstrap。扁平buffer按返回顺序保存，不能把相邻返回事件当作相邻时间步。
- 尾批按剩余预算给worker分配相差最多1条的配额，允许不能整除worker数的预算。
  若会留下单样本批次，提前将上一批缩短1条以保留至少2条。整个调用至少需要2条。
- 回调实时收到相互对齐的actions/rewards/new_obs/infos/dones以及`worker_indices`。
  每次回调代表一个就绪组；回调次数不等于向量步数。保存间隔按实际返回样本计数。
- 提前停止后不再派发新动作，收回并统计已派出动作，放弃优化未完成批次。
- 标准SB3 worker仍先reset再返回终止数据。该worker的reset不会阻止其它worker推进，
  但不能完全消除最后配额或最后一次reset的等待。

## 课程与回调兼容性

训练中的`env_method('set_...', ...)`按worker排队，在其当前step/reset完成后、
下一动作前执行，覆盖普通、rollout、range、workspace课程和惩罚调度。
已启动回合保留环境记录的真实phase/difficulty。不要把当前全局课程标签覆盖到旧回合。
独立评估使用自己的环境；启动配置审计在异步收集开始前同步执行。

自定义回调不能在收集中修改策略参数。收集中对训练worker的阻塞查询（get_attr、
env_method非setter等）明确报错；应移到rollout边界，或选择`--sampler sync`。
SDE不受此后端支持；训练入口使用普通Box动作，支持Box和Dict观测。

## 记录与恢复

### fast 课程的七场景自适应混合

普通 PPO 默认新训练已启用七场景训练回合课程并关闭独立评估，显式覆盖及续训规则见
[训练默认模式](ppo_training_defaults.md)。

`fast` 的前14阶段与40%成功、50%承载抬升、40%稳定夹持的晋级门槛保持原定义。
通过最后阶段后进入第15阶段，七场景均用已掌握难度，直到原定训练步数预算结束。
初始混合与原巩固阶段相同：复杂静态、复杂初始形状的简单整体运动各30%，其余各8%。
`consolidate` 仍使用固定比例；`strict` 保持原课程。

移植自静态位置恢复分支的 `adaptive_scene_success_v1`：进入自适应阶段后每新增
500,000训练步，在到期后的首个完整rollout边界更新一次。每个场景使用最近最多100个
有效本阶段回合的成功率，EMA系数0.25，初始平滑成功率0.5；缺少样本时保留上一值。
先给每类8%，剩余概率按 `(1 - 平滑成功率)^1.5` 分配，超过30%的部分重新分配；
所有场景均全成功时平均分配剩余概率。再沿目标分布方向限制每类单次最多变化
3个百分点，保持总和为1。跨过多个到期点时只做一次有界更新，不补做连串更新。

移植来源为 `fix/ppo-static-placement-recovery-20261017` 工作目录中未提交的
`rl/rollout_curriculum.py`（相对包目录），源文件SHA256为
`c7e98aa3761949c183a6c18f315a15f25531247405214a1e196d0e6c707044b7`；
该功能不在该分支的 `031c49f` 提交内。

一个rollout内固定使用同一混合配置，已开始的回合保留reset时的场景与难度。
更新不触发额外reset；SB3在上个rollout最后一步自动reset的回合也保留原配置。
`rollout_mix_updates.jsonl` 记录成功率、样本数、更新前后权重、实际／计划更新时间。
checkpoint的 `rollout_gate_state.terminal_sampling` 保存权重、EMA、起始步数、
下次更新时间与计数；续训在首次worker reset前恢复权重，再恢复回调状态。
损坏或不兼容的采样状态报错，不静默换回默认值。

保留原 `ordered_rollout_gate_fast_v2` 晋级版本，采样器另有版本，避免使尚未完成的
晋级统计失效。旧fast checkpoint若已通过第14阶段，续训时进入自适应阶段；
尚未通过则继续原阶段。没有采样状态的旧档案从进入该阶段的续训步数重新计算50万步。
这只描述当前源码的行为；已启动的训练不会热更新，新的源码也不替换历史冻结实验。

`training_config.json`记录requested/effective sampler和采样协议；
`training_health.json.async_rollout`记录各worker配额/实际数量、场景样本数、
最大进度差、批耗时及是否已排空。
`sampler_progress.json`每约10秒记录真实返回且尚未优化的样本进度；它不代表优化完成。

保存模型可以用普通`PPO.load`评估，也可通过训练入口从既有普通PPO checkpoint恢复。
恢复使用当前命令选择的采样器；环境、在途rollout本身仍不在checkpoint中。

实现参考了`perf/ppo-async-rollouts-20261013@9eda3ec`的固定配额方案，
并适配了实时回调、setter排队、精确尾批、停止排空、字典观测及dev指标。
没有合入其速度课程、控制层改动或未来观测。
