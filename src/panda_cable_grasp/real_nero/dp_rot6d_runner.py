"""Standalone real-robot inference wrapper for Plan-B Visual Diffusion Policy (rot6d_so3).

Self-contained: does NOT require diffusers, mujoco, or modifying the main repo.
Dependencies: numpy, scipy, cv2, torch, torchvision.

Usage on the lab laptop:
    from real_nero_dp_runner import RealNeroDPRunner

    runner = RealNeroDPRunner(
        checkpoint_path="checkpoint_best.pt",
        device="cuda",          # or "cpu"
        sampler="ddim",         # "ddim" (fast, default 16 steps) or "ddpm" (100 steps)
        inference_steps=16,
        action_horizon=8,       # execute 8 steps (@ 25 Hz = 0.32 s) per chunk
        delay_ms=0.0,           # optional artificial observation delay for 4.3(2) latency test
        control_hz=25.0,
    )
    runner.reset(seed=0)

    # Inside your 25 Hz real-robot loop:
    #   opst_rgb:  H x W x 3 uint8 RGB (from top/opst camera, auto-resized to 160x120)
    #   wrist_rgb: H x W x 3 uint8 RGB (from wrist camera, auto-resized to 160x120)
    #   hand_pos:  (3,) float32 world/base XYZ (same frame as training hand_position)
    #   hand_quat: (4,) float32 wxyz quaternion (same frame as training hand_quaternion)
    target_pos, target_quat_wxyz, gripper_open = runner.step(
        opst_rgb, wrist_rgb, hand_pos, hand_quat
    )
    # gripper_open is bool (True => open 0.05, False => close 0.00)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as vision_models


# ---------- Rotation helpers (exact match to training rotation.py) ----------

def wxyz_to_rotation(quaternion: np.ndarray) -> Rotation:
    q = np.asarray(quaternion, dtype=np.float64)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def rotation_to_6d(rotation: Rotation) -> np.ndarray:
    matrix = rotation.as_matrix()
    return matrix[..., :, :2].reshape(matrix.shape[:-2] + (6,)).astype(np.float32)


def rotation_from_6d(values: np.ndarray) -> Rotation:
    values = np.asarray(values, dtype=np.float64)
    scalar = values.ndim == 1
    flat = values.reshape(-1, 3, 2)
    a = flat[:, :, 0]
    b = flat[:, :, 1]
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b - np.sum(a * b, axis=1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    matrix = np.stack((a, b, np.cross(a, b)), axis=-1)
    return Rotation.from_matrix(matrix[0] if scalar else matrix)


def decode_relative(current_6d: np.ndarray, delta_rotvec: np.ndarray) -> np.ndarray:
    q = (rotation_from_6d(current_6d) * Rotation.from_rotvec(delta_rotvec)).as_quat()
    return q[..., [3, 0, 1, 2]].astype(np.float32)


def normalize_array(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return 2.0 * (np.asarray(value, dtype=np.float32) - low) / np.maximum(high - low, 1e-6) - 1.0


def denormalize_array(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return low + 0.5 * (np.asarray(value, dtype=np.float32) + 1.0) * (high - low)


# ---------- Exact model modules (matching training state_dict keys) ----------

def _replace_batchnorm_with_groupnorm(module: nn.Module, features_per_group: int = 16) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            groups = max(1, child.num_features // features_per_group)
            setattr(module, name, nn.GroupNorm(groups, child.num_features))
        else:
            _replace_batchnorm_with_groupnorm(child, features_per_group)


class SpatialSoftmax(nn.Module):
    def __init__(self, input_channels: int, input_height: int, input_width: int, num_keypoints: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.keypoint_projection = nn.Conv2d(input_channels, num_keypoints, kernel_size=1)
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, input_width),
            np.linspace(-1.0, 1.0, input_height),
            indexing="xy",
        )
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(1, input_height * input_width)).float())
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(1, input_height * input_width)).float())
        self.temperature = float(temperature)
        self.num_keypoints = num_keypoints

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        feature = self.keypoint_projection(feature)
        batch = feature.shape[0]
        attention = F.softmax(feature.reshape(batch, self.num_keypoints, -1) / self.temperature, dim=-1)
        expected_x = torch.sum(self.pos_x * attention, dim=-1, keepdim=True)
        expected_y = torch.sum(self.pos_y * attention, dim=-1, keepdim=True)
        return torch.cat((expected_x, expected_y), dim=-1)


class ResNet18SpatialSoftmaxEncoder(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        network = vision_models.resnet18(weights=None)
        _replace_batchnorm_with_groupnorm(network)
        self.backbone = nn.Sequential(*list(network.children())[:-2])
        fh = math.ceil(cfg["crop_height"] / 32)
        fw = math.ceil(cfg["crop_width"] / 32)
        self.spatial_softmax = SpatialSoftmax(512, fh, fw, cfg["spatial_num_keypoints"])
        self.projection = nn.Linear(cfg["spatial_num_keypoints"] * 2, cfg["image_feature_dim"])
        self.image_height = int(cfg["image_height"])
        self.image_width = int(cfg["image_width"])
        self.crop_height = int(cfg["crop_height"])
        self.crop_width = int(cfg["crop_width"])

    def _crop(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[-2:] != (self.image_height, self.image_width):
            image = F.interpolate(image, size=(self.image_height, self.image_width), mode="bilinear", align_corners=False)
        if (self.crop_height, self.crop_width) == (self.image_height, self.image_width):
            return image
        top = (self.image_height - self.crop_height) // 2
        left = (self.image_width - self.crop_width) // 2
        return image[:, :, top : top + self.crop_height, left : left + self.crop_width]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = self._crop(image)
        feature = self.backbone(image)
        keypoints = self.spatial_softmax(feature)
        return self.projection(keypoints.flatten(start_dim=1))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float().reshape(-1, 1)
        half = self.dimension // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        frequencies = torch.exp(-scale * torch.arange(half, device=value.device, dtype=value.dtype))
        embedding = value * frequencies.reshape(1, -1)
        result = torch.cat((embedding.sin(), embedding.cos()), dim=-1)
        if result.shape[-1] < self.dimension:
            result = F.pad(result, (0, self.dimension - result.shape[-1]))
        return result


class Conv1dBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, kernel_size: int, groups: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, output_channels),
            nn.Mish(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, condition_dim: int, kernel_size: int, groups: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(input_channels, output_channels, kernel_size, groups),
            Conv1dBlock(output_channels, output_channels, kernel_size, groups),
        ])
        self.condition_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(condition_dim, output_channels * 2),
            nn.Unflatten(-1, (-1, 1)),
        )
        self.residual_conv = nn.Conv1d(input_channels, output_channels, 1) if input_channels != output_channels else nn.Identity()
        self.output_channels = output_channels

    def forward(self, value: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        result = self.blocks[0](value)
        modulation = self.condition_encoder(condition).reshape(condition.shape[0], 2, self.output_channels, 1)
        result = modulation[:, 0] * result + modulation[:, 1]
        result = self.blocks[1](result)
        return result + self.residual_conv(value)


class Downsample1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, 2, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.conv(value)


class Upsample1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, 4, 2, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.conv(value)


class ConditionalUnet1D(nn.Module):
    def __init__(self, input_dim: int, global_condition_dim: int, diffusion_step_embed_dim: int, down_dims: tuple[int, ...], kernel_size: int, groups: int) -> None:
        super().__init__()
        all_dims = [input_dim, *down_dims]
        start_dim = down_dims[0]
        condition_dim = diffusion_step_embed_dim + global_condition_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, condition_dim, kernel_size, groups),
            ConditionalResidualBlock1D(mid_dim, mid_dim, condition_dim, kernel_size, groups),
        ])
        self.down_modules = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(in_out):
            is_last = index >= len(in_out) - 1
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, condition_dim, kernel_size, groups),
                ConditionalResidualBlock1D(dim_out, dim_out, condition_dim, kernel_size, groups),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))
        self.up_modules = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = index >= len(in_out) - 1
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_out * 2, dim_in, condition_dim, kernel_size, groups),
                ConditionalResidualBlock1D(dim_in, dim_in, condition_dim, kernel_size, groups),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size, groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: Union[torch.Tensor, int], global_condition: torch.Tensor) -> torch.Tensor:
        value = sample.moveaxis(-1, -2)
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], dtype=torch.long, device=value.device)
        elif timestep.ndim == 0:
            timestep = timestep[None]
        timestep = timestep.to(device=value.device).expand(value.shape[0])
        condition = torch.cat((self.diffusion_step_encoder(timestep), global_condition), dim=-1)
        skips = []
        for r1, r2, down in self.down_modules:
            value = r2(r1(value, condition), condition)
            skips.append(value)
            value = down(value)
        for mod in self.mid_modules:
            value = mod(value, condition)
        for r1, r2, up in self.up_modules:
            value = torch.cat((value, skips.pop()), dim=1)
            value = up(r2(r1(value, condition), condition))
        return self.final_conv(value).moveaxis(-1, -2)


class StandaloneVisualDP(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.state_dim = 9 if cfg.get("rotation_format") == "rot6d_so3" else 6
        self.action_dim = 7
        self.opst_encoder = ResNet18SpatialSoftmaxEncoder(cfg)
        self.wrist_encoder = ResNet18SpatialSoftmaxEncoder(cfg)
        per_obs = 2 * int(cfg["image_feature_dim"]) + self.state_dim
        self.denoiser = ConditionalUnet1D(
            input_dim=self.action_dim,
            global_condition_dim=int(cfg["observation_horizon"]) * per_obs,
            diffusion_step_embed_dim=int(cfg["diffusion_step_embed_dim"]),
            down_dims=tuple(cfg["unet_down_dims"]),
            kernel_size=int(cfg["unet_kernel_size"]),
            groups=int(cfg["unet_groups"]),
        )
        steps = int(cfg["diffusion_steps"])
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = [min(1.0 - alpha_bar((i + 1) / steps) / alpha_bar(i / steps), 0.999) for i in range(steps)]
        betas_t = torch.tensor(betas, dtype=torch.float32)
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas_t, dim=0), persistent=False)

    def encode_condition(self, opst_cam: torch.Tensor, wrist_cam: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        b, k = opst_cam.shape[:2]
        opst = self.opst_encoder(opst_cam.reshape(b * k, *opst_cam.shape[2:]))
        wrist = self.wrist_encoder(wrist_cam.reshape(b * k, *wrist_cam.shape[2:]))
        cond = torch.cat((opst, wrist, state.reshape(b * k, -1)), dim=-1)
        return cond.reshape(b, -1)

    @torch.no_grad()
    def sample(
        self,
        opst_cam: torch.Tensor,
        wrist_cam: torch.Tensor,
        state: torch.Tensor,
        sampler: str = "ddim",
        inference_steps: int = 16,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        cond = self.encode_condition(opst_cam, wrist_cam, state)
        T = int(self.cfg["diffusion_steps"])
        clip_sample = bool(self.cfg.get("clip_sample", True))
        x = torch.randn((opst_cam.shape[0], int(self.cfg["prediction_horizon"]), self.action_dim), device=cond.device, generator=generator)
        timesteps = torch.linspace(T - 1, 0, int(inference_steps), device=cond.device).round().long()

        for i, t in enumerate(timesteps):
            t_int = int(t.item())
            eps = self.denoiser(x, t, cond)
            alpha_t = self.alphas_cumprod[t_int]
            x0 = (x - (1.0 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
            if clip_sample:
                x0 = x0.clamp(-1.0, 1.0)
            if i == len(timesteps) - 1:
                x = x0
                break
            t_prev = int(timesteps[i + 1].item())
            alpha_prev = self.alphas_cumprod[t_prev]
            if sampler == "ddim":
                x = alpha_prev.sqrt() * x0 + (1.0 - alpha_prev).sqrt() * eps
            elif sampler == "ddpm":
                beta_t = 1.0 - alpha_t
                beta_prev = 1.0 - alpha_prev
                cur_beta = 1.0 - alpha_t / alpha_prev
                c0 = alpha_prev.sqrt() * cur_beta / beta_t
                ct = alpha_t.sqrt() * beta_prev / beta_t
                var = (beta_prev / beta_t * cur_beta).clamp(min=0.0)
                x = c0 * x0 + ct * x
                if t_int > 0 and float(var) > 0.0:
                    x = x + var.sqrt() * torch.randn(x.shape, device=x.device, generator=generator)
            else:
                raise ValueError(f"Unsupported sampler: {sampler}")
        return x


class RealNeroDPRunner:
    """Drop-in real-robot runner for Plan-B rot6d_so3 Visual DP checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "cuda",
        sampler: str = "ddim",
        inference_steps: int = 16,
        action_horizon: int | None = None,
        delay_ms: float = 0.0,
        control_hz: float = 25.0,
        use_ema: bool = True,
    ) -> None:
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        payload = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        if payload.get("format") != "panda_cable_diffusion_policy_v2":
            raise ValueError(f"Unexpected checkpoint format: {payload.get('format')}")
        self.cfg = dict(payload["config"])
        if self.cfg.get("rotation_format") != "rot6d_so3":
            raise ValueError(f"Expected rot6d_so3 checkpoint, got {self.cfg.get('rotation_format')}")

        self.model = StandaloneVisualDP(self.cfg).to(self.device)
        weights = payload["ema_model"] if (use_ema and payload.get("ema_model") is not None) else payload["model"]
        self.model.load_state_dict(weights)
        self.model.eval()

        self.state_low = np.asarray(payload["state_low"], dtype=np.float32)
        self.state_high = np.asarray(payload["state_high"], dtype=np.float32)
        self.action_low = np.asarray(payload["action_low"], dtype=np.float32)
        self.action_high = np.asarray(payload["action_high"], dtype=np.float32)

        self.obs_h = int(self.cfg["observation_horizon"])
        self.exec_h = int(action_horizon if action_horizon is not None else self.cfg["action_horizon"])
        self.img_w = int(self.cfg["image_width"])
        self.img_h = int(self.cfg["image_height"])
        roi = payload.get("opst_crop_roi_norm")
        self.opst_crop_roi_norm = tuple(float(v) for v in roi) if roi is not None else None
        self.sampler = sampler
        self.inference_steps = int(inference_steps)
        self.delay_steps = max(0, int(round(float(delay_ms) * float(control_hz) / 1000.0)))

        self._generator: torch.Generator | None = None
        self.reset()

    def reset(self, seed: int | None = 0) -> None:
        self._opst_hist: deque[np.ndarray] = deque(maxlen=self.obs_h)
        self._wrist_hist: deque[np.ndarray] = deque(maxlen=self.obs_h)
        self._state_hist: deque[np.ndarray] = deque(maxlen=self.obs_h)
        self._delay_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=self.delay_steps + 1)
        self._action_queue: deque[tuple[np.ndarray, np.ndarray, bool]] = deque()
        self._last_raw_state = np.zeros(9, dtype=np.float32)
        if seed is None:
            self._generator = None
        else:
            self._generator = torch.Generator(device=self.device)
            self._generator.manual_seed(int(seed))

    def _preprocess_obs(
        self,
        opst_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        hand_pos: np.ndarray,
        hand_quat_wxyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        opst_arr = np.asarray(opst_rgb)
        if self.opst_crop_roi_norm is not None:
            y0f, y1f, x0f, x1f = self.opst_crop_roi_norm
            H, W = opst_arr.shape[:2]
            y0 = max(0, min(H - 1, int(round(y0f * H))))
            y1 = max(y0 + 1, min(H, int(round(y1f * H))))
            x0 = max(0, min(W - 1, int(round(x0f * W))))
            x1 = max(x0 + 1, min(W, int(round(x1f * W))))
            opst_arr = opst_arr[y0:y1, x0:x1]
        interp_opst = cv2.INTER_LINEAR if (opst_arr.shape[0] < self.img_h or opst_arr.shape[1] < self.img_w) else cv2.INTER_AREA
        opst = cv2.resize(opst_arr, (self.img_w, self.img_h), interpolation=interp_opst).astype(np.float32) / 255.0
        wrist = cv2.resize(np.asarray(wrist_rgb), (self.img_w, self.img_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        pos = np.asarray(hand_pos, dtype=np.float32).reshape(3)
        r6 = rotation_to_6d(wxyz_to_rotation(np.asarray(hand_quat_wxyz, dtype=np.float32).reshape(4)))
        raw_state = np.concatenate([pos, r6], axis=0).astype(np.float32)
        return opst, wrist, raw_state

    def step(
        self,
        opst_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        hand_pos: np.ndarray,
        hand_quat_wxyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Advance one 25 Hz control tick.

        Returns:
            target_pos:       (3,) float32 target end-effector XYZ (m)
            target_quat_wxyz: (4,) float32 target end-effector quaternion (w, x, y, z)
            gripper_open:     bool (True = open 0.05, False = close 0.00)
        """
        obs_now = self._preprocess_obs(opst_rgb, wrist_rgb, hand_pos, hand_quat_wxyz)
        self._delay_buf.append(obs_now)
        while len(self._delay_buf) < self.delay_steps + 1:
            self._delay_buf.appendleft(obs_now)
        opst, wrist, raw_state = self._delay_buf[0]

        self._last_raw_state[:] = raw_state
        norm_state = np.clip(normalize_array(raw_state, self.state_low, self.state_high), -1.0, 1.0).astype(np.float32)
        self._opst_hist.append(opst)
        self._wrist_hist.append(wrist)
        self._state_hist.append(norm_state)
        while len(self._opst_hist) < self.obs_h:
            self._opst_hist.appendleft(opst.copy())
            self._wrist_hist.appendleft(wrist.copy())
            self._state_hist.appendleft(norm_state.copy())

        if not self._action_queue:
            opst_t = torch.from_numpy(np.asarray(self._opst_hist).transpose(0, 3, 1, 2))[None].to(self.device)
            wrist_t = torch.from_numpy(np.asarray(self._wrist_hist).transpose(0, 3, 1, 2))[None].to(self.device)
            state_t = torch.from_numpy(np.asarray(self._state_hist))[None].to(self.device)
            norm_chunk = self.model.sample(
                opst_t, wrist_t, state_t,
                sampler=self.sampler,
                inference_steps=self.inference_steps,
                generator=self._generator,
            )[0].detach().cpu().numpy()
            delta_chunk = denormalize_array(norm_chunk, self.action_low, self.action_high)
            abs_pos = delta_chunk[:, :3] + self._last_raw_state[None, :3]
            abs_quat = decode_relative(self._last_raw_state[3:9], delta_chunk[:, 3:6])
            grip_open = delta_chunk[:, 6] > 0.0
            for i in range(min(self.exec_h, len(abs_pos))):
                self._action_queue.append((abs_pos[i].astype(np.float32), abs_quat[i].astype(np.float32), bool(grip_open[i])))

        return self._action_queue.popleft()
