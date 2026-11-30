# MuJoCo 动态线缆抓取

本分支包含六个核心线缆场景和 Panda、NERO 两种机器人。环境使用固定 0.02 m 线缆离散与 `enhanced7_continuous_v1` 执行管线。当前基准的增强控制周期为 40 ms。

## 安装与检查

```bash
python -m pip install -e ".[rl,dynamicvla,diffusion,dev]"
python -m pytest
panda-cable-grasp --help
panda-cable-benchmark --help
panda-cable-rl-train --help
panda-cable-rl-eval --help
```

| 场景 | 注册名 |
| --- | --- |
| S1 静态 | `cable_static_v1` |
| S2a 整体运动 · 匀速直线 | `cable_directed_motion_v1` |
| S2b 整体运动 · 随机 | `cable_random_motion_v1` |
| S3a 纯形变 · 周期 | `cable_periodic_deformation_v1` |
| S3b 纯形变 · 双波 | `cable_two_wave_deformation_v1` |
| S4 整体运动＋形变 | `cable_combined_motion_v1` |

S1、S2a 和 S2b 需要初始形状库。将与训练或评测 split 匹配的库放在 `outputs/motion_banks/`，或向基准和 PPO 入口传递 `--initial-shape-bank-dir`。库的格式为 NumPy NPZ，包含种子和初始形状快照。详见[基准协议](docs/reference/experiment_protocol.md)。

## 保留入口

| 方法 | 入口 |
| --- | --- |
| Scripted | `panda-cable-grasp`、`panda-cable-benchmark` |
| PPO-State | `panda-cable-rl-train`、`panda-cable-rl-eval` |
| PPO-PC | 训练用 `panda-cable-rl-train --observation-mode pointcloud`，评测用 `python tools/experiments/evaluate_pointcloud_ppo.py` |
| Diffusion Policy | `panda-cable-diffusion-train`、`panda-cable-diffusion-eval` |
| Low-Dim Diffusion Policy | `python -m panda_cable_grasp.cli.run_lowdim_diffusion_policy` |
| DynamicVLA | `panda-cable-dynamicvla` |
| π0.5 | `python -m panda_cable_grasp.cli.run_pi05` |

现有数据可通过 `panda-cable-dataset-check` 检查，并通过 `panda-cable-dataset-convert` 转换。历史场景和实验文档可在验收基点 `381e0b8` 查阅。
