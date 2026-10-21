# 普通 PPO 接近、对齐奖励连续结算

将实验提交 `4bbc4b609a3ed10e3a7f1ea84544d964533afe3c` 的连续几何势能结算思路
单独适配到普通自由选点任务的 `session_height_v1`。未引入该实验的
`session_target_v1`、指定节点协议、工作区、训练监督器或其他改动。

该 profile 在未夹持、夹持和松脱时都逐控制步计算：

- 接近奖励：`6 * (previous_distance - current_distance)`。
- 对齐奖励：`2 * (current_alignment_potential - previous_alignment_potential)`。
- 对齐势能仍为 `exp(-(distance / alignment_distance_scale)**2) * alignment_score`，
  不改变原来的距离与平面夹爪朝向定义。

不再在夹持时跳过负增量或清空对齐基准。几何量不变时，夹持/松脱本身不触发这两项
奖励；若距离和对齐势能回到初始值，这两项的未折扣奖励之和分别为零。
向初始状态之外退让可以产生负奖励，随后恢复仍正常产生正奖励；不增加高水位、
奖励余额下限或额外松脱退款。

`legacy`、`physical_progress_v1/v2` 以及现有指定节点任务的接近、对齐路径保持原样。
其他奖励、公共成功判定、课程和执行约束不变。原有比例奖励回落结算修复继续保留。

环境 info 和原生训练配置写入
`approach_progress_accounting_version=continuous_geometric_potential_v1`。
使用此源码续训 `session_height_v1` 时会使用新规则；复现历史奖励需要原冻结源码。
训练中的折扣、其他奖励及终止时刻仍会影响总回报；闭环未折扣结算正确不能替代
策略效果验证。

回归测试通过生产 `_reward` 检查每一步累计势能差、夹持/松脱循环、无几何变化的
状态切换、新回合基准、版本记录及其他普通 profile 的原有行为。测试中的几何输入
为受控构造，不作为实际物理轨迹或模型成功率证据。
