# 完整控制线路配置

现在以 `--control-pipeline` 选择从策略动作到执行器的完整线路。解析器位于
`env/control_pipeline.py`，不更改 IK、连续参考、桌面投影、PD 或物理积分算法。

| 线路名 | 新建运行的行为 |
|---|---|
| `enhanced7_continuous_v1`（默认） | 瞬时yaw、0.018m/0.080rad增量、竖直纠正50、默认关闭加速度限制及IK加速度约束、连续第五层、NERO对照包PD |
| `enhanced6_bounded_dls_v1` | 旧增量0.010m/0.020rad、累加yaw、原增强6姿态控制、默认不启用IK加速度约束、公共第四层、历史第五层、NERO旧放大PD |
| `legacy` | 更早的控制器和动作约定、原生PD、关闭增强桌面保护 |

三套配置均保留机器人各自的关节能力和力矩范围；Panda始终以其原生PD为基准。
完整线路中，增强7默认关闭加速度限制及IK加速度约束，增强6沿用默认开启公共加速度限制。
两者默认保留速度限制和桌面保护；增强7的连续执行参考及PD配置不变。
规则、DynamicVLA、Diffusion Policy、π0.5等入口也从此解析器取得下游配置。
因此新建这些入口默认使用完整增强7组合；需要关闭保护时须明确指定，运行记录标为自定义。

```bash
panda-cable-rl-train --control-pipeline enhanced7_continuous_v1
panda-cable-grasp --headless --trials 1 --control-pipeline enhanced7_continuous_v1
panda-cable-rl-train --control-pipeline enhanced6_bounded_dls_v1
```

`--execution-profile` 继续选择机器人/策略接口组合。`--controller-profile` 是兼容旧命令的
底层入口；CLI中也可用于选择对应的基础线路，不允许与不同名字的 `--control-pipeline`
同时使用。任务、奖励、成功条件、场景和模型权重不属于控制线路，继续独立管理。

## 六层与策略适配

完整记录包含：

1. 动作增量尺度、工作区投影、夹爪开闭阈值；
2. yaw解码模式、竖直纠正增益和动作接口；
3. full6求解参数、奇异性处理、关节/末端边界、IK加速度模式和权重；
4. 协调IK检查式入口或公共限幅；
5. 连续/历史执行、参考速度/加速度、桌面及可选通用几何保护参数；
6. 实际编译后的七关节Kp/Kd、重力补偿、力矩范围和物理/控制周期。

PPO的第一、二层由 `rl_config` 驱动。规则方法使用其绝对位姿适配器，
DynamicVLA等使用其模型动作适配器，不把不同策略接口强行转成PPO的5维增量。
记录里的 `layers.strategy_input` 和 `layers.adapter` 明确标明实际接口/配置；
非RL方法的 `rl` 为空。各适配器保留其原有IK/关节目标生成方式，第四层到第六层共享
底层执行线路；`layers.full6` 记录可用增强控制器参数，是否走该求解器由记录的适配器配置决定。

## 显式修改和直接创建环境

```python
from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig

env = CableGraspEnv(EnvConfig(
    robot="panda",
    control_pipeline="enhanced7_continuous_v1",
    control_pipeline_overrides={"table_execution_guard_enabled": False},
))
snapshot = env.control_pipeline_configuration()
```

RL接口支持同名 `control_pipeline`、`control_pipeline_overrides` 参数；
显式传入的 `RLConfig` 作为上游参数覆盖。直接创建 `CableGraspEnv()` 或没有指定旧控制器的
RL环境时使用完整默认线路。单独提供原始 `EnvConfig` 或底层 `controller_profile` 的历史Python
调用保留旧语义，不静默替换其开关；推荐新代码显式选择 `control_pipeline`。

与基础线路不一致的生效控制参数会记录为：

```json
{"name": "custom", "base_pipeline": "enhanced7_continuous_v1", "overrides": {"...": "..."}}
```

相同线路还会随机器人和策略适配器产生不同的完整哈希；名字代表版本化配置模板，
哈希代表本次最终生效配置。原始低层Python设置也根据实际值记录，不能冒充完整默认配置。

## 保存与恢复

`execution_configuration()`、环境info、PPO训练/评估manifest以及主要策略录制记录中
新增 `control_pipeline_config`，包含schema、基础名称、实际env/rl参数、六层描述、覆盖项
和规范JSON的SHA256。保存的内容使用实际编译增益和边界，不只保存一个模板名字。

```bash
panda-cable-rl-train --control-pipeline-config training_config.json
```

此选项也接受单独导出的完整snapshot。Python可以用
`EnvConfig(control_pipeline_config=snapshot)` 恢复非RL环境，或用
`VerticalDownRLCableGraspEnv(control_pipeline_config=snapshot, robot=...)` 恢复RL环境。
非RL适配器快照不能作为RL控制配置加载。该选项只恢复控制线路，不加载策略权重或奖励/任务。

续训/评估自动恢复checkpoint旁的完整snapshot，显式CLI覆盖仍优先，并标记custom。
历史记录没有snapshot时沿用原来的分散字段恢复逻辑：缺失yaw字段恢复累加，缺失IK加速度
开关保持关闭，历史已开启但无模式时恢复hard。绝不因为新默认升级旧模型。
主动使用 `--control-pipeline` 可以显式重选线路，但动作接口兼容检查仍然生效。

恢复时检查snapshot哈希、机器人、求解器常量、桌面参数、物理步长、关节范围和力矩范围；
不一致即报错。记录的PD覆盖可以恢复，硬件/模型边界不会被覆盖。损坏的snapshot不回退到默认。

参考加速度与IK软惩罚始终不是实际物理加速度硬限幅；本次配置重构不改变这一点。
