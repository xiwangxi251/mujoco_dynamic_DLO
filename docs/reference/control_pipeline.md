# 控制配置快照

`env/control_pipeline.py` 定义 `enhanced7_continuous_v1` 的配置与序列化。评测和训练清单记录基础配置、执行层参数、显式覆盖项及 SHA-256。恢复时核对配置指纹和已编译执行参数。
