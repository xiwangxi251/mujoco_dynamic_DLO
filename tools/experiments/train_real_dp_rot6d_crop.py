#!/usr/bin/env python3
"""Train Plan-B real-robot Visual Diffusion Policy (rot6d_so3) with tabletop opst ROI crop.

Supports:
  - Resolution-independent normalized opst ROI crop (`--opst-crop-roi y0 y1 x0 x1`, e.g. 0.5 1.0 0.2 1.0)
    applied BEFORE resizing to 160x120 (exact match to real_nero_dp_runner.py at deployment).
  - Configurable U-Net channel widths (`--unet-down-dims 512 1024 2048` or `256 512 1024`).
  - Precomputed normalized (state, action_chunk) tensors in RAM (bit-exact with DiffusionEpisodeDataset,
    eliminates per-step SciPy CPU bottleneck).
  - Exact same stratified 43 train / 6 val split (seed 20261217) & train-only normalization bounds.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset

from panda_cable_grasp.diffusion_policy.config import DiffusionPolicyConfig, denormalize_array
from panda_cable_grasp.diffusion_policy.dataset import DiffusionEpisodeDataset, _episode_record, _find_trajectories
from panda_cable_grasp.diffusion_policy.model import DiffusionPolicy
from panda_cable_grasp.diffusion_policy.rotation import rotation_from_6d
from panda_cable_grasp.diffusion_policy.train import ExponentialMovingAverage


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def crop_and_resize_video(frames: np.ndarray, roi_norm: tuple[float, float, float, float] | None, out_w: int, out_h: int) -> np.ndarray:
    """Apply normalized [y0, y1, x0, x1] crop to (T, H, W, 3) uint8 video and resize to (out_h, out_w)."""
    if roi_norm is None:
        return frames
    y0f, y1f, x0f, x1f = roi_norm
    T, H, W, C = frames.shape
    y0 = max(0, min(H - 1, int(round(y0f * H))))
    y1 = max(y0 + 1, min(H, int(round(y1f * H))))
    x0 = max(0, min(W - 1, int(round(x0f * W))))
    x1 = max(x0 + 1, min(W, int(round(x1f * W))))
    out = np.empty((T, out_h, out_w, C), dtype=np.uint8)
    for t in range(T):
        cropped = frames[t, y0:y1, x0:x1]
        out[t] = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return out


def apply_consistent_color_jitter(
    img: torch.Tensor,
    brightness: float = 0.12,
    contrast: float = 0.12,
    saturation: float = 0.10,
) -> torch.Tensor:
    out = img
    if brightness > 0:
        out = out * (1.0 + random.uniform(-brightness, brightness))
    if contrast > 0:
        c = 1.0 + random.uniform(-contrast, contrast)
        mean = out.mean(dim=(-3, -2, -1), keepdim=True)
        out = (out - mean) * c + mean
    if saturation > 0:
        s = 1.0 + random.uniform(-saturation, saturation)
        gray = 0.2989 * out[:, 0:1] + 0.5870 * out[:, 1:2] + 0.1140 * out[:, 2:3]
        out = (out - gray) * s + gray
    return out.clamp(0.0, 1.0)


class PrecomputedSplitDataset(Dataset):
    """Fast RAM-precomputed dataset with exact rot6d_so3 chunks + optional opst ROI crop."""

    def __init__(
        self,
        base: DiffusionEpisodeDataset,
        opst_crop_roi: tuple[float, float, float, float] | None = None,
        augment: bool = False,
    ) -> None:
        self.base = base
        self.augment = augment
        self.samples = base.samples
        self.action_low = base.action_low
        self.action_high = base.action_high
        self.state_low = base.state_low
        self.state_high = base.state_high
        self.obs_h = base.config.observation_horizon
        self.pred_h = base.config.prediction_horizon

        # Preload and (optionally) crop all videos for this split
        self.videos: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for ep_i in base.episode_indices:
            opst, wrist = base._videos(ep_i)
            opst_proc = crop_and_resize_video(
                opst, opst_crop_roi, base.config.image_width, base.config.image_height
            )
            self.videos[ep_i] = (opst_proc, wrist)

        # Precompute normalized state history (N, K, 9) and normalized action chunk (N, Tp, 7)
        N = len(self.samples)
        self.states_norm = np.empty((N, self.obs_h, base.records[0].state.shape[-1]), dtype=np.float32)
        self.actions_norm = np.empty((N, self.pred_h, 7), dtype=np.float32)
        self.hist_indices = np.empty((N, self.obs_h), dtype=np.int32)
        self.ep_ids = np.empty(N, dtype=np.int32)

        for idx, (ep_i, fr_i) in enumerate(self.samples):
            rec = base.records[ep_i]
            hist = [max(0, fr_i - self.obs_h + 1 + o) for o in range(self.obs_h)]
            fut = [min(len(rec.action) - 1, fr_i + o) for o in range(self.pred_h)]
            target = rec.action[fut].copy()
            target[:, :3] -= rec.state[fr_i, :3]
            cur_rot = rotation_from_6d(rec.state[fr_i, 3:9])
            target[:, 3:6] = (cur_rot.inv() * Rotation.from_rotvec(target[:, 3:6])).as_rotvec()

            self.states_norm[idx] = base._normalized(rec.state[hist], self.state_low, self.state_high)
            self.actions_norm[idx] = base._normalized(target, self.action_low, self.action_high)
            self.hist_indices[idx] = hist
            self.ep_ids[idx] = ep_i

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_i = int(self.ep_ids[idx])
        hist = self.hist_indices[idx]
        opst, wrist = self.videos[ep_i]
        opst_t = torch.from_numpy(opst[hist].transpose(0, 3, 1, 2)).float() / 255.0
        wrist_t = torch.from_numpy(wrist[hist].transpose(0, 3, 1, 2)).float() / 255.0
        if self.augment:
            opst_t = apply_consistent_color_jitter(opst_t)
            wrist_t = apply_consistent_color_jitter(wrist_t)
        return {
            "opst_cam": opst_t,
            "wrist_cam": wrist_t,
            "state": torch.from_numpy(self.states_norm[idx]),
            "action": torch.from_numpy(self.actions_norm[idx]),
        }


def build_ema_model(model: DiffusionPolicy, ema: ExponentialMovingAverage, device: torch.device) -> DiffusionPolicy:
    ema_model = copy.deepcopy(model).to(device)
    ema_model.load_state_dict(ema.state_dict())
    ema_model.eval()
    return ema_model


@torch.no_grad()
def evaluate_deterministic_val_loss(
    ema_model: DiffusionPolicy,
    val_loader: DataLoader,
    device: torch.device,
    seed: int = 12345,
) -> float:
    ema_model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    losses: list[float] = []
    for batch in val_loader:
        opst_cam = batch["opst_cam"].to(device)
        wrist_cam = batch["wrist_cam"].to(device)
        state = batch["state"].to(device)
        action = batch["action"].to(device)
        condition = ema_model.encode_condition(opst_cam, wrist_cam, state)
        timestep = torch.randint(
            0, ema_model.config.diffusion_steps, (action.shape[0],), device=device, generator=gen
        )
        noise = torch.randn(action.shape, device=device, dtype=action.dtype, generator=gen)
        noisy_action = ema_model.schedule.add_noise(action, noise, timestep)
        pred = ema_model.denoiser(noisy_action, timestep, condition)
        losses.append(float(F.mse_loss(pred, noise).item()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def sample_ddim(
    model: DiffusionPolicy,
    opst_cam: torch.Tensor,
    wrist_cam: torch.Tensor,
    state: torch.Tensor,
    num_steps: int = 16,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    condition = model.encode_condition(opst_cam, wrist_cam, state)
    B = opst_cam.shape[0]
    shape = (B, model.config.prediction_horizon, model.action_dim)
    x = torch.randn(shape, device=condition.device, generator=generator)
    alphas_cumprod = model.schedule.inference.alphas_cumprod.to(condition.device)
    T = model.config.diffusion_steps
    timesteps = torch.linspace(T - 1, 0, num_steps, device=condition.device).round().long()
    clip_sample = model.config.clip_sample

    for i, t in enumerate(timesteps):
        t_int = int(t.item())
        eps = model.denoiser(x, t, condition)
        alpha_t = alphas_cumprod[t_int]
        x0_pred = (x - (1.0 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
        if clip_sample:
            x0_pred = x0_pred.clamp(-1.0, 1.0)
        if i == len(timesteps) - 1:
            x = x0_pred
        else:
            t_prev = int(timesteps[i + 1].item())
            alpha_prev = alphas_cumprod[t_prev]
            x = alpha_prev.sqrt() * x0_pred + (1.0 - alpha_prev).sqrt() * eps
    return x


@torch.no_grad()
def evaluate_chunk_rollout(
    ema_model: DiffusionPolicy,
    val_ds: PrecomputedSplitDataset,
    static_ep_set: set[int],
    device: torch.device,
    sampler: str = "ddim16",
    stride: int = 4,
    batch_size: int = 32,
    seed: int = 777,
) -> dict[str, Any]:
    ema_model.eval()
    action_low = val_ds.action_low
    action_high = val_ds.action_high
    exec_h = ema_model.config.action_horizon

    eval_indices = [
        i for i, (ep_idx, fr_idx) in enumerate(val_ds.samples)
        if fr_idx % stride == 0
    ]

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    per_group = {"all": [], "static": [], "dynamic": []}
    for b0 in range(0, len(eval_indices), batch_size):
        b_idx = eval_indices[b0 : b0 + batch_size]
        items = [val_ds[i] for i in b_idx]
        opst = torch.stack([it["opst_cam"] for it in items]).to(device)
        wrist = torch.stack([it["wrist_cam"] for it in items]).to(device)
        state = torch.stack([it["state"] for it in items]).to(device)
        gt_norm = torch.stack([it["action"] for it in items]).numpy()

        if sampler == "ddpm100":
            pred_norm = ema_model.sample(opst, wrist, state, generator=gen).cpu().numpy()
        elif sampler == "ddim16":
            pred_norm = sample_ddim(ema_model, opst, wrist, state, num_steps=16, generator=gen).cpu().numpy()
        else:
            raise ValueError(sampler)

        pred = denormalize_array(pred_norm, action_low, action_high)
        gt = denormalize_array(gt_norm, action_low, action_high)

        for k, ds_i in enumerate(b_idx):
            ep_idx, _ = val_ds.samples[ds_i]
            pos_err_mm = np.linalg.norm(pred[k, :, :3] - gt[k, :, :3], axis=-1) * 1000.0
            r_pred = Rotation.from_rotvec(pred[k, :, 3:6])
            r_gt = Rotation.from_rotvec(gt[k, :, 3:6])
            rot_err_deg = np.degrees(np.linalg.norm((r_gt.inv() * r_pred).as_rotvec(), axis=-1))
            grip_acc = ((pred[k, :, 6] > 0.0) == (gt[k, :, 6] > 0.0)).astype(np.float32)

            rec = {
                "pos0_mm": float(pos_err_mm[0]),
                "pos_exec_mm": float(pos_err_mm[:exec_h].mean()),
                "pos_full_mm": float(pos_err_mm.mean()),
                "rot0_deg": float(rot_err_deg[0]),
                "rot_exec_deg": float(rot_err_deg[:exec_h].mean()),
                "rot_full_deg": float(rot_err_deg.mean()),
                "grip0_acc": float(grip_acc[0]),
                "grip_exec_acc": float(grip_acc[:exec_h].mean()),
                "grip_full_acc": float(grip_acc.mean()),
            }
            per_group["all"].append(rec)
            per_group["static" if ep_idx in static_ep_set else "dynamic"].append(rec)

    one = val_ds[eval_indices[0]]
    opst1 = one["opst_cam"][None].to(device)
    wrist1 = one["wrist_cam"][None].to(device)
    state1 = one["state"][None].to(device)
    single_ms = []
    for _ in range(10):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if sampler == "ddpm100":
            _ = ema_model.sample(opst1, wrist1, state1, generator=gen)
        else:
            _ = sample_ddim(ema_model, opst1, wrist1, state1, num_steps=16, generator=gen)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    summary: dict[str, Any] = {
        "sampler": sampler,
        "num_eval_chunks": len(eval_indices),
        "single_chunk_latency_ms_median": float(np.median(single_ms[2:])),
    }
    for grp, recs in per_group.items():
        if not recs:
            continue
        summary[grp] = {
            "n_chunks": len(recs),
            "pos0_mm_mean": float(np.mean([r["pos0_mm"] for r in recs])),
            "pos0_mm_med": float(np.median([r["pos0_mm"] for r in recs])),
            "pos_exec_mm_mean": float(np.mean([r["pos_exec_mm"] for r in recs])),
            "pos_exec_mm_med": float(np.median([r["pos_exec_mm"] for r in recs])),
            "pos_full_mm_mean": float(np.mean([r["pos_full_mm"] for r in recs])),
            "rot0_deg_mean": float(np.mean([r["rot0_deg"] for r in recs])),
            "rot_exec_deg_mean": float(np.mean([r["rot_exec_deg"] for r in recs])),
            "rot_exec_deg_med": float(np.median([r["rot_exec_deg"] for r in recs])),
            "rot_full_deg_mean": float(np.mean([r["rot_full_deg"] for r in recs])),
            "grip0_acc": float(np.mean([r["grip0_acc"] for r in recs])),
            "grip_exec_acc": float(np.mean([r["grip_exec_acc"] for r in recs])),
            "grip_full_acc": float(np.mean([r["grip_full_acc"] for r in recs])),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opst-crop-roi", type=float, nargs=4, default=[0.50, 1.00, 0.20, 1.00],
                        help="Normalized [y0, y1, x0, x1] crop for opst_cam before 160x120 resize")
    parser.add_argument("--unet-down-dims", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    output = args.output.expanduser().resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    opst_roi = tuple(float(v) for v in args.opst_crop_roi)
    down_dims = tuple(int(v) for v in args.unet_down_dims)

    config = DiffusionPolicyConfig(
        observation_horizon=2,
        prediction_horizon=16,
        action_horizon=8,
        image_height=120,
        image_width=160,
        crop_height=112,
        crop_width=152,
        unet_down_dims=down_dims,
        batch_size=args.batch_size,
        epochs=5000,
        learning_rate=args.lr,
        weight_decay=1e-6,
        warmup_steps=500,
        grad_clip_norm=1.0,
        num_workers=0,
        cache_episodes=64,
        seed=args.seed,
        rotation_format="rot6d_so3",
    )

    traj_paths = _find_trajectories([args.data_dir])
    records = [
        _episode_record(p, action_source="applied", gripper_threshold=None, rotation_format="rot6d_so3")
        for p in traj_paths
    ]
    n_eps = len(records)
    assert n_eps == 49, f"Expected 49 episodes, got {n_eps}"

    static_indices = list(range(0, 15))
    dynamic_indices = list(range(15, n_eps))
    rng = np.random.default_rng(args.seed)
    val_static = sorted(rng.choice(static_indices, size=2, replace=False).tolist())
    val_dynamic = sorted(rng.choice(dynamic_indices, size=4, replace=False).tolist())
    val_indices = sorted(val_static + val_dynamic)
    train_indices = sorted([i for i in range(n_eps) if i not in set(val_indices)])
    static_set = set(static_indices)

    print(f"Split (seed={args.seed}): train={len(train_indices)}, val={val_indices} | opst_roi={opst_roi} | down_dims={down_dims}", flush=True)

    train_norm_ds = DiffusionEpisodeDataset.from_records([records[i] for i in train_indices], config=config)
    norm_bounds = (
        train_norm_ds.state_low,
        train_norm_ds.state_high,
        train_norm_ds.action_low,
        train_norm_ds.action_high,
    )

    train_base = DiffusionEpisodeDataset.from_records(
        records, config=config, episode_indices=train_indices, normalization_bounds=norm_bounds
    )
    val_base = DiffusionEpisodeDataset.from_records(
        records, config=config, episode_indices=val_indices, normalization_bounds=norm_bounds
    )

    t0 = time.perf_counter()
    train_ds = PrecomputedSplitDataset(train_base, opst_crop_roi=opst_roi, augment=True)
    val_ds = PrecomputedSplitDataset(val_base, opst_crop_roi=opst_roi, augment=False)
    print(f"Preloaded & precomputed 49 episodes in {time.perf_counter() - t0:.2f} s "
          f"(train_frames={len(train_ds)}, val_frames={len(val_ds)})", flush=True)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    device = torch.device(args.device)
    model = DiffusionPolicy(config).to(device)
    ema = ExponentialMovingAverage(model, config.ema_power)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model ready on {device} (params={param_count:,}, down_dims={down_dims})", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = args.max_steps

    def lr_lambda(step: int) -> float:
        if step < config.warmup_steps:
            return max(1e-8, (step + 1) / max(1, config.warmup_steps))
        progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def make_checkpoint(epoch: int, global_step: int) -> dict[str, Any]:
        return {
            "format": "panda_cable_diffusion_policy_v2",
            "model": model.state_dict(),
            "ema_model": ema.state_dict(),
            "config": asdict(config),
            "opst_crop_roi_norm": list(opst_roi),
            "state_low": train_ds.state_low.tolist(),
            "state_high": train_ds.state_high.tolist(),
            "action_low": train_ds.action_low.tolist(),
            "action_high": train_ds.action_high.tolist(),
            "action_source": "applied",
            "gripper_source": "applied",
            "state_format": "dynamicvla_absolute_xyz_rot6d",
            "action_format": "dynamicvla_chunk_delta_xyz_so3_rotvec_gripper",
            "gripper_threshold": None,
            "epoch": epoch,
            "global_step": global_step,
            "split": {
                "seed": args.seed,
                "train_indices": train_indices,
                "val_indices": val_indices,
                "val_static": val_static,
                "val_dynamic": val_dynamic,
            },
        }

    metrics_path = output / "training_metrics.csv"
    chunk_eval_history: list[dict[str, Any]] = []
    best_chunk_pos_mm = float("inf")
    best_chunk_step = 0
    global_step = 0
    t_start = time.perf_counter()

    with metrics_path.open("w", encoding="utf-8", newline="") as mf:
        writer = csv.DictWriter(
            mf, fieldnames=("epoch", "step", "train_loss", "ema_val_loss", "lr", "elapsed_s")
        )
        writer.writeheader()

        epoch = 0
        while global_step < total_steps:
            epoch += 1
            model.train()
            epoch_losses: list[float] = []
            for batch in train_loader:
                if global_step >= total_steps:
                    break
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model.forward_loss(**batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                optimizer.step()
                ema.update(model)
                scheduler.step()
                epoch_losses.append(float(loss.item()))
                global_step += 1

                if global_step in (100, 500) or global_step % 2500 == 0:
                    elapsed = time.perf_counter() - t_start
                    sps = global_step / max(elapsed, 1e-6)
                    eta_min = (total_steps - global_step) / max(sps, 1e-6) / 60.0
                    print(
                        f"step={global_step}/{total_steps} epoch={epoch} "
                        f"loss={loss.item():.5f} lr={optimizer.param_groups[0]['lr']:.2e} "
                        f"speed={sps:.1f} step/s eta={eta_min:.1f} min",
                        flush=True,
                    )

                if global_step in (5000, 10000, 15000, 20000, 25000, total_steps):
                    ckpt = make_checkpoint(epoch, global_step)
                    if global_step in (10000, 20000, total_steps):
                        torch.save(ckpt, output / f"checkpoint_step_{global_step:06d}.pt")
                    ema_model = build_ema_model(model, ema, device)
                    ev_ddim = evaluate_chunk_rollout(
                        ema_model, val_ds, static_set, device, sampler="ddim16", stride=4
                    )
                    ev_rec = {"step": global_step, "epoch": epoch, "ddim16": ev_ddim}
                    if global_step == total_steps:
                        ev_rec["ddpm100"] = evaluate_chunk_rollout(
                            ema_model, val_ds, static_set, device, sampler="ddpm100", stride=4
                        )
                    chunk_eval_history.append(ev_rec)
                    a, d, s = ev_ddim["all"], ev_ddim["dynamic"], ev_ddim["static"]
                    if a["pos_exec_mm_mean"] < best_chunk_pos_mm:
                        best_chunk_pos_mm = a["pos_exec_mm_mean"]
                        best_chunk_step = global_step
                        torch.save(ckpt, output / "checkpoint_best_chunk.pt")
                    print(
                        f"[CHUNK EVAL step={global_step} DDIM-16 ({ev_ddim['single_chunk_latency_ms_median']:.1f}ms)] "
                        f"ALL: pos0={a['pos0_mm_mean']:.1f}mm exec={a['pos_exec_mm_mean']:.1f}mm(med {a['pos_exec_mm_med']:.1f}) rot={a['rot_exec_deg_mean']:.2f}deg grip={a['grip_exec_acc']*100:.1f}% | "
                        f"DYN: exec={d['pos_exec_mm_mean']:.1f}mm rot={d['rot_exec_deg_mean']:.2f}deg grip={d['grip_exec_acc']*100:.1f}% | "
                        f"STAT: exec={s['pos_exec_mm_mean']:.1f}mm rot={s['rot_exec_deg_mean']:.2f}deg grip={s['grip_exec_acc']*100:.1f}% "
                        f"(best_exec={best_chunk_pos_mm:.1f}mm @ {best_chunk_step})",
                        flush=True,
                    )
                    del ema_model
                    model.train()

            train_loss = float(np.mean(epoch_losses))
            ema_val_loss = None
            if epoch % 10 == 0 or global_step >= total_steps:
                ema_model = build_ema_model(model, ema, device)
                ema_val_loss = evaluate_deterministic_val_loss(ema_model, val_loader, device)
                del ema_model
                torch.save(make_checkpoint(epoch, global_step), output / "checkpoint_latest.pt")

            writer.writerow({
                "epoch": epoch,
                "step": global_step,
                "train_loss": f"{train_loss:.6f}",
                "ema_val_loss": "" if ema_val_loss is None else f"{ema_val_loss:.6f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.8e}",
                "elapsed_s": f"{time.perf_counter() - t_start:.1f}",
            })
            mf.flush()

    # Final DDPM-100 + DDIM-16 on checkpoint_best_chunk.pt
    best_payload = torch.load(output / "checkpoint_best_chunk.pt", map_location=device, weights_only=False)
    best_model = DiffusionPolicy(config).to(device)
    best_model.load_state_dict(best_payload["ema_model"])
    best_model.eval()
    best_eval = {
        "checkpoint": "checkpoint_best_chunk.pt",
        "step": int(best_payload["global_step"]),
        "epoch": int(best_payload["epoch"]),
        "ddim16": evaluate_chunk_rollout(best_model, val_ds, static_set, device, sampler="ddim16", stride=4),
        "ddpm100": evaluate_chunk_rollout(best_model, val_ds, static_set, device, sampler="ddpm100", stride=4),
    }
    (output / "val_chunk_eval.json").write_text(
        json.dumps({"best_chunk_checkpoint_eval": best_eval, "periodic_chunk_evals": chunk_eval_history}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "format": "panda_cable_diffusion_policy_v2",
        "method": "real_nero_visual_dp_rot6d_so3_tablecrop",
        "opst_crop_roi_norm": list(opst_roi),
        "unet_down_dims": list(down_dims),
        "model_parameter_count": param_count,
        "data_dir": str(args.data_dir.resolve()),
        "total_episodes": n_eps,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "best_chunk_step": best_chunk_step,
        "best_chunk_pos_exec_mm": best_chunk_pos_mm,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "checkpoints": [
            "checkpoint_best_chunk.pt",
            "checkpoint_latest.pt",
            "checkpoint_step_010000.pt",
            "checkpoint_step_020000.pt",
            f"checkpoint_step_{total_steps:06d}.pt",
        ],
    }
    (output / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"DONE total_elapsed_s={time.perf_counter() - t_start:.1f} best_chunk_step={best_chunk_step} best_exec={best_chunk_pos_mm:.1f}mm", flush=True)


if __name__ == "__main__":
    main()
