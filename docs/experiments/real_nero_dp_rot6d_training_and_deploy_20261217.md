# Real NERO Plan-B Visual Diffusion Policy (`rot6d_so3` + Tabletop ROI Crop)

> Training & deployment handoff for the lab laptop (`feat/real-nero-dp-rot6d`, branched from `feat/real-nero-deploy @ d798cd0`).

## 1. Why `rot6d_so3` + Tabletop ROI Crop (vs legacy Euler DP)

Auditing the 49 real-robot demonstrations (`dp_dataset_20261216.zip`, exported by `real_nero/demo_export.py` at 25.0 Hz, 6,323 steps, 0 NaNs, 98/98 video frame counts exact) revealed three critical points:

1. **Euler XYZ gimbal lock**: During top-down grasping, end-effector pitch (`euler_y`) has median `1.531 rad` (`87.7°`), with **58.5%** of frames within `2.9°` of the `90°` singularity. While true geodesic rotation delta median is `2.0°`, raw `euler_xyz` delta P95 explodes to `173°` (`16.6%` of steps have `|euler_diff| > 1.0 rad` while geodesic `< 0.2 rad`).
   - **Fix (Plan B)**: State uses **9D `[xyz (3), rot6d (6)]`**; chunk actions use **7D `[dxyz (3), local_SO3_rotvec (3), gripper (1)]`** relative to the current frame's pose (`R_cur^T @ R_fut`). Train-only `rotvec` q01/q99 bounds drop cleanly to `max |rotvec| = 0.781 rad (44.8°)`.
2. **Stratified static vs dynamic split**: Episodes `00–14` (15 eps) are quasi-static (`1.5–9.5 px` pre-grasp centroid excursion); episodes `15–48` (34 eps) are clearly moving (`27.5–51.3 px`).
   - **Fix**: Deterministic stratified split (`seed=20261217`): **43 train** (13 static + 30 dynamic, 5,460 frames) / **6 val** (`static=[1, 13]`, `dynamic=[28, 36, 44, 45]`, 863 frames). Normalization bounds (`q01/q99`) are fit **strictly on the 43 training episodes**.
3. **Top-view background distraction (`opst_cam`)**: Across all 49 episodes (including lifted end frames), the green snake lies strictly within `x ∈ [40, 159]`, `y ∈ [64, 119]` in `160×120` coordinates. The top 50% (`y < 60`) contains the operator, laptop, doors, and white wall; the left 20% (`x < 32`) contains the idle second arm and rope coil.
   - **Fix**: Apply normalized ROI crop **`opst_crop_roi_norm = [0.50, 1.00, 0.20, 1.00]`** (equivalent to `y=[240:480], x=[128:640]` on `640×480` raw RGB) BEFORE resizing to `160×120`. This ROI is saved inside the checkpoint (`payload["opst_crop_roi_norm"]`) and applied automatically by `RealNeroDPRunner`.

---

## 2. Training Configuration (`tools/experiments/train_real_dp_rot6d_crop.py`)

- **Model**: Dual independent `ResNet18 (GroupNorm) + SpatialSoftmax (32 keypoints -> 64-d)` visual encoders (`opst_cam`, `wrist_cam`) + 9-d state -> FiLM `ConditionalUnet1D` + EMA (`power=0.75`).
- **Best deployed variant (`crop_fast`, 91.5M params, `699 MB`)**:
  - `unet_down_dims = (256, 512, 1024)` (3× smaller and ~40% faster than `(512, 1024, 2048)` while achieving *better* held-out validation error on 49 demonstrations).
  - `observation_horizon = 2`, `prediction_horizon = 16`, `action_horizon = 8` (25 Hz -> 0.32 s per executed chunk).
  - `image_size = (160, 120)`, `crop = (112, 152)` (random crop in train, center crop in eval), temporally consistent photometric jitter (`brightness=0.12, contrast=0.12, saturation=0.10`).
  - `batch_size = 32`, `AdamW(lr=1e-4, wd=1e-6)`, 500-step linear warmup + cosine decay to `30,000` steps (`shuffle=True` over RAM-preloaded frames).
  - Trained on `node151` GPU 3 (`/data1/hxai/mujoco/outputs/real_nero_dp_rot6d_20261217/models/visual_dp_rot6d_crop_fast_s20261217/checkpoint_best_chunk.pt`).

---

## 3. Held-Out Validation Results (6 Val Episodes: `static=[1,13], dynamic=[28,36,44,45]`)

| Variant | Sampler | Latency (TITAN RTX) | All `pos0` | All 8-step mean (med) | All rot / grip | Dynamic (4 eps) | Static (2 eps) |
|---|---|---:|---:|---:|---|---|---|
| **`crop_fast` (`91.5M`, 30k, recommended)** | `DDIM-16` | `145.3 ms` | **`12.8 mm`** | **`20.3 mm` (`17.0`)** | `4.69°` / `98.1%` | `19.0 mm` / `3.77°` / `98.2%` | **`22.7 mm`** / `6.45°` / `97.8%` |
| **`crop_fast` (`91.5M`, 30k, recommended)** | `DDPM-100` | `951.3 ms` | `12.8 mm` | `20.3 mm` (`17.4`) | `4.68°` / `98.4%` | `18.6 mm` / `3.68°` / `98.7%` | `23.5 mm` / `6.59°` / `97.8%` |
| Full-frame baseline (`282M`, 30k) | `DDIM-16` | `230.6 ms` | `13.6 mm` | `21.3 mm` | `4.60°` / `98.2%` | `18.4 mm` / `3.56°` / `98.3%` | `26.8 mm` / `6.60°` / `98.0%` |

End-to-end `RealNeroDPRunner` replay check on held-out dynamic `episode_0028`:
- `DDIM-16`: `pos mean 10.6 mm (med 8.7 mm)`, `rot 2.21°`, `grip 100.0%`, replan `173.0 ms`
- **`DDIM-8` (recommended for real-time 25 Hz)**: `pos mean 10.4 mm (med 8.6 mm)`, `rot 2.18°`, `grip 100.0%`, replan `89.9 ms`

---

## 4. Exact Real-Robot Deployment Contract (`src/panda_cable_grasp/real_nero/dp_rot6d_runner.py`)

`RealNeroDPRunner` is self-contained (requires only `numpy`, `scipy`, `cv2`, `torch`, `torchvision` — no `diffusers` or `mujoco` needed inside the runner itself).

### Inputs at each 25 Hz control tick
1. **`opst_rgb`**: `(H, W, 3)` `uint8` **RGB** (NOT BGR! Convert OpenCV `BGR -> RGB` before passing). Raw `640×480` is fine; the runner automatically applies `opst_crop_roi_norm = (0.5, 1.0, 0.2, 1.0)` and resizes to `160×120`.
2. **`wrist_rgb`**: `(H, W, 3)` `uint8` **RGB** (NOT BGR!). Raw `640×480` is auto-resized to `160×120`.
3. **`hand_pos` `(3,)` & `hand_quat_wxyz` `(4,)`**: **MUST match `demo_export.py` FK frame!** Specifically, compute them via `JointTargetForwardKinematics(nero.xml).poses(meas_q_rad[None])` (same grasp-center pose and `wxyz` quaternion convention used to export `hand_position` / `hand_quaternion` during training).

### Outputs
- **`target_pos` `(3,)`**: Target grasp-center XYZ in the same MuJoCo NERO frame (m).
- **`target_quat_wxyz` `(4,)`**: Target hand orientation quaternion `(w, x, y, z)`.
- **`gripper_open` `bool`**: `True` -> open (`0.05` / open gripper), `False` -> close (`0.00` / close gripper).

### Minimal Example
```python
from panda_cable_grasp.real_nero.dp_rot6d_runner import RealNeroDPRunner

runner = RealNeroDPRunner(
    "checkpoint_crop_fast_best_chunk.pt",
    device="cuda",        # falls back to cpu if no cuda
    sampler="ddim",
    inference_steps=8,    # fast (~90 ms on TITAN RTX), zero accuracy loss vs 16
    action_horizon=8,     # execute 8 steps (@ 25 Hz = 0.32 s) per replan
    delay_ms=0.0,         # set 80.0 / 160.0 for artificial latency ablation
    control_hz=25.0,
)
runner.reset(seed=0)

# Inside 25 Hz loop (after moving arm to ready pose):
target_pos, target_quat_wxyz, gripper_open = runner.step(
    opst_rgb, wrist_rgb, hand_pos, hand_quat_wxyz
)
```

### Real-Robot Safety Checklist Before Closing the Loop
1. **Color order check**: Verify `opst_rgb` and `wrist_rgb` are **RGB** (`cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)`), NOT raw OpenCV BGR (passing BGR turns the green snake purple and breaks vision!).
2. **Coordinate frame check**: Compare `hand_pos` / `hand_quat_wxyz` at ready pose against `episode_0000.npz` step 0 (`hand_pos ≈ [-0.226, 0.171, 0.243]`).
3. **Dry-run / step clamp**: Keep existing `solve_bounded_full6` joint velocity/position guards and table-Z floor clamp active; run 1–2 air/high-Z dry runs first before letting it touch the desk.
4. **Chunk timing**: Replanning happens once every `action_horizon=8` ticks (`320 ms`); cached steps take `< 2 ms`. Monitor actual replan time on the laptop GPU and consider `action_horizon=4..8` if moving snake speed requires tighter feedback.
