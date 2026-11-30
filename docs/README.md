# 文档导航

## 核心规范（DynaDLO v2）

- [项目总入口](../README.md)：12 场景总览、安装与资产配置、16 个 CLI 常用命令速查。
- [基准物理与协议规范](reference/benchmark_specification.md)：线缆离散模型、6 ID + 6 S4 OOD 定义、实测标定表、25 Hz 与 0.80 s 预热及成功判定协议。
- [基线方法、评测与示范采集指南](reference/methods_and_evaluation.md)：7 个基线的公平性对照、统一评测与延迟消融、通用示范采集与四套格式转换、新策略接入指南。
- [代码架构与 CLI 索引](reference/architecture.md)：瘦身后的模块结构、数据流、16 个 CLI 索引与测试套件说明。

## 专项参考与实验记录

- [核心场景协议简明备忘](reference/experiment_protocol.md)：25 Hz / 0.80 s / 预烘焙形状库与 RL 默认缩放速查。
- [环境实现](environment.md)：线缆离散、驱动、初态与诊断细节。
- [控制管线](reference/control_pipeline.md)：`enhanced7_continuous_v1` 配置、保存与恢复契约。
- [PPO 训练默认配置](reference/ppo_training_defaults.md)：训练入口与默认超参。
- [六场景运动标定报告](experiments/scenes/cable_six_motion_family_calibration_20261130.md) · [S4 OOD 标定报告](experiments/s4_ood_calibration_20261130.md) · [阶段 5 验收报告](experiments/benchmark_v2_stage5_smoke_20261201.md)
- [实验记录目录](experiments/README.md)

历史实验和退役模块参考保存在验收基点 `381e0b8` 与归档前 `dev` 分支。
