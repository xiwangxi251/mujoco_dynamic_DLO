"""Native 50 Hz human-viewing capture independent of policy-camera images."""
from __future__ import annotations

import json
import subprocess

import mujoco
import numpy as np

from .recording import EpisodeRecorder


class _Encoder:
    def __init__(self, path, width, height, fps):
        self.process = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "16", "-threads", "2",
            "-g", "12", "-keyint_min", "12", "-sc_threshold", "0", "-bf", "0",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)
        self.closed = False

    def write(self, rgb):
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def release(self):
        if not self.closed:
            self.closed = True
            self.process.stdin.close()
            if self.process.wait() != 0:
                raise RuntimeError("H.264 video encoder failed")


class HumanEpisodeRecorder(EpisodeRecorder):
    """Capture real physics states at 50 Hz, retaining their exact timestamps."""

    def __init__(self, env, episode_dir, *, video_fps=50.0, record_wrist=False):
        if video_fps != 50.0:
            raise ValueError("Human-viewing recordings require 50 fps")
        self._human_renderer = None
        self._frame_physics_states = []
        self._frame_physics_times = []
        super().__init__(env, episode_dir, video_fps=video_fps, record_wrist=record_wrist)
        try:
            self._global_writer.release()
            if self._wrist_writer is not None:
                self._wrist_writer.release()
            self._global_writer = None
            self._wrist_writer = None
            model = self.base_env.model
            camera_names = [self.base_env.config.dynamicvla_opst_camera_name]
            if record_wrist:
                camera_names.append(self.base_env.config.dynamicvla_wrist_camera_name)
            self._camera_provenance = []
            for name in camera_names:
                camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                if camera_id < 0:
                    raise ValueError(f"recording camera not found: {name}")
                world_quat = np.empty(4)
                mujoco.mju_mat2Quat(world_quat, self.base_env.data.cam_xmat[camera_id])
                self._camera_provenance.append({
                    "name": name, "source": "EnvConfig named camera and compiled MuJoCo model",
                    "body_id": int(model.cam_bodyid[camera_id]),
                    "local_position_m": model.cam_pos[camera_id].tolist(),
                    "local_quaternion_wxyz": model.cam_quat[camera_id].tolist(),
                    "initial_world_position_m": self.base_env.data.cam_xpos[camera_id].tolist(),
                    "initial_world_quaternion_wxyz": world_quat.tolist(),
                    "vertical_fov_degrees": float(model.cam_fovy[camera_id]),
                })
            model.vis.global_.offwidth = max(1280, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(960, model.vis.global_.offheight)
            self._human_renderer = mujoco.Renderer(model, height=960, width=1280)
            self._global_writer = _Encoder(self.artifacts.global_video, 1280, 960, video_fps)
            if record_wrist:
                self._wrist_writer = _Encoder(self.artifacts.wrist_video, 1280, 960, video_fps)
            if self.base_env.video_step_observer is not None:
                raise RuntimeError("another video recorder is attached")
            self.base_env.video_step_observer = self._physics_frame
        except BaseException:
            self.close()
            raise

    def _write_frame(self, state_index):
        state = np.empty(self.state_size, dtype=np.float64)
        mujoco.mj_getState(self.base_env.model, self.base_env.data, state, self.state_spec)
        self._frame_physics_states.append(state)
        self._frame_physics_times.append(float(self.base_env.data.time))
        cameras = [(self.base_env.config.dynamicvla_opst_camera_name, self._global_writer)]
        if self._wrist_writer is not None:
            cameras.append((self.base_env.config.dynamicvla_wrist_camera_name, self._wrist_writer))
        for camera, writer in cameras:
            self._human_renderer.update_scene(self.base_env.data, camera=camera)
            writer.write(self._human_renderer.render())
        self._frame_state_indices.append(state_index)
        self._frame_times.append(float(self.base_env.data.time))

    def _physics_frame(self):
        if self.base_env.data.time + 1e-10 >= self._next_frame_time:
            # Intermediate 50 Hz frames have their own exact full-physics state.
            self._write_frame(-1)
            self._next_frame_time += 1.0 / self.video_fps

    def finish(self, metadata):
        artifacts = super().finish(metadata)
        with np.load(artifacts.trajectory, allow_pickle=False) as source:
            arrays = {key: source[key] for key in source.files}
        arrays.update(video_states=np.stack(self._frame_physics_states),
                      video_state_times=np.asarray(self._frame_physics_times, dtype=np.float64))
        np.savez_compressed(artifacts.trajectory, **arrays)
        document = json.loads(artifacts.metadata.read_text(encoding="utf-8"))
        document["human_recording"] = {
            "width": 1280, "height": 960, "fps": 50, "codec": "h264",
            "crf": 16, "gop_frames": 12, "b_frames": 0,
            "native_capture": True, "interpolation": False,
            "frame_state_key": "video_states", "frame_time_key": "video_state_times",
            "cameras": self._camera_provenance, "mujoco_version": mujoco.__version__,
        }
        artifacts.metadata.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        return artifacts

    def close(self):
        if getattr(self.base_env, "video_step_observer", None) == self._physics_frame:
            self.base_env.video_step_observer = None
        try:
            if not getattr(self, "_closed", True):
                self._closed = True
                errors = []
                for writer in (self._global_writer, self._wrist_writer):
                    if writer is not None:
                        try:
                            writer.release()
                        except Exception as error:
                            errors.append(error)
                if errors:
                    raise errors[0]
        finally:
            if self._human_renderer is not None:
                self._human_renderer.close()
                self._human_renderer = None
