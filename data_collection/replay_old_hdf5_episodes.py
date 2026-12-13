#!/usr/bin/env python3
"""Replay episodes recorded by the CIS2 dVRK data recorder."""

import argparse
import glob
import os
import sys
import time

import h5py
import numpy as np


ARM_JOINTS = 6
JAW_JOINTS = 1


def load_start_pose_from_episode(path):
    """Return the mean first recorded joint position from a file or directory."""
    files = (
        [path]
        if os.path.isfile(path)
        else sorted(
            glob.glob(os.path.join(path, "*.hdf5"))
            + glob.glob(os.path.join(path, "*.h5"))
        )
    )
    positions = []
    for filename in files:
        with h5py.File(filename, "r") as episode:
            if "observations/qpos" not in episode:
                raise ValueError(f"{filename}: missing required dataset observations/qpos")
            qpos = episode["observations/qpos"]
            if (
                qpos.ndim != 2
                or qpos.shape[0] == 0
                or qpos.shape[1] < ARM_JOINTS + JAW_JOINTS
            ):
                raise ValueError(
                    f"{filename}: observations/qpos must have at least one row and "
                    f"{ARM_JOINTS + JAW_JOINTS} columns"
                )
            position = np.asarray(
                qpos[0, :ARM_JOINTS + JAW_JOINTS], dtype=np.float32
            )
            if not np.all(np.isfinite(position)):
                raise ValueError(f"{filename}: start pose must contain only finite values")
            positions.append(position)

    if not positions:
        raise FileNotFoundError(f"No episodes found: {path}")

    position = np.mean(positions, axis=0)
    return position[:ARM_JOINTS], position[ARM_JOINTS:ARM_JOINTS + JAW_JOINTS]


def load_episodes(input_dir):
    """Load and validate replay data while leaving video frames on disk."""
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"Episode directory does not exist: {input_dir}")

    paths = sorted(glob.glob(os.path.join(input_dir, "episode_*.hdf5")))
    if not paths:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {input_dir}")

    episodes = []
    for path in paths:
        with h5py.File(path, "r") as episode:
            missing = [key for key in ("action", "timestamp") if key not in episode]
            if missing:
                raise ValueError(f"{path}: missing required dataset(s): {', '.join(missing)}")

            action = np.asarray(episode["action"], dtype=np.float32)
            timestamps = np.asarray(episode["timestamp"], dtype=np.float64)
            qpos = _optional_array(episode, "observations/qpos", np.float32)
            qvel = _optional_array(episode, "observations/qvel", np.float32)
            force_key = next(
                (key for key in ("measured_cf", "spatial_cf", "joint_force")
                 if key in episode),
                None,
            )
            force = np.asarray(episode[force_key], dtype=np.float32) if force_key else None
            image_indices = _optional_array(episode, "image_indices", np.int64)
            image_group = episode.get("observations/images")
            camera_names = sorted(image_group.keys()) if image_group is not None else []
            if image_indices is None and camera_names:
                if any(
                    image_group[camera].ndim != 4
                    or image_group[camera].shape[0] != len(action)
                    for camera in camera_names
                ):
                    raise ValueError(
                        f"{path}: camera images without image_indices must have "
                        "one frame per action sample"
                    )
                image_indices = np.arange(len(action), dtype=np.int64)
            if image_indices is not None:
                if image_indices.ndim != 1 or np.any(np.diff(image_indices) <= 0):
                    raise ValueError(f"{path}: image_indices must be a strictly increasing vector")
                if len(image_indices) and (
                    image_indices[0] < 0 or image_indices[-1] >= len(action)
                ):
                    raise ValueError(f"{path}: image_indices refer outside the action trajectory")
                for camera in camera_names:
                    image_dataset = image_group[camera]
                    if image_dataset.ndim != 4 or image_dataset.shape[-1] not in (1, 3, 4):
                        raise ValueError(
                            f"{path}: observations/images/{camera} must have "
                            "(N, height, width, channels) shape"
                        )
                    if image_dataset.shape[0] != len(image_indices):
                        raise ValueError(
                            f"{path}: observations/images/{camera} has "
                            f"{image_dataset.shape[0]} frames but image_indices has "
                            f"{len(image_indices)} entries"
                        )
            color_order = episode.attrs.get("color_order", "rgb")
            if isinstance(color_order, bytes):
                color_order = color_order.decode("ascii")

        if action.ndim != 2 or action.shape[1] != ARM_JOINTS + JAW_JOINTS:
            raise ValueError(
                f"{path}: expected action shape (N, {ARM_JOINTS + JAW_JOINTS}), "
                f"got {action.shape}"
            )
        if timestamps.ndim != 1 or len(timestamps) != len(action):
            raise ValueError(
                f"{path}: timestamp shape {timestamps.shape} does not match "
                f"{len(action)} action samples"
            )
        if len(action) == 0:
            raise ValueError(f"{path}: episode has no action samples")
        if not np.all(np.isfinite(action)) or not np.all(np.isfinite(timestamps)):
            raise ValueError(f"{path}: actions and timestamps must contain only finite values")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
            raise ValueError(f"{path}: timestamps must be strictly increasing")

        for name, values in (("qpos", qpos), ("qvel", qvel), ("force", force)):
            if values is not None:
                if values.ndim != 2 or values.shape[0] != len(action):
                    raise ValueError(
                        f"{path}: {name} must be a 2D array with {len(action)} rows, "
                        f"got {values.shape}"
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"{path}: {name} must contain only finite values")

        episodes.append({
            "path": path,
            "action": action,
            "timestamps": timestamps,
            "qpos": qpos,
            "qvel": qvel,
            "force": force,
            "force_name": force_key,
            "image_indices": image_indices,
            "camera_names": camera_names,
            "color_order": str(color_order).lower(),
        })

    return episodes


def _optional_array(episode, key, dtype):
    return np.asarray(episode[key], dtype=dtype) if key in episode else None


def _joint_labels(dim):
    labels = [f"arm {joint + 1}" for joint in range(min(dim, ARM_JOINTS))]
    if dim > ARM_JOINTS:
        labels.append("jaw")
    labels.extend(f"joint {joint + 1}" for joint in range(len(labels), dim))
    return labels


def _force_labels(name, dim):
    if name in ("measured_cf", "spatial_cf", "body_cf") and dim >= 6:
        return ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"] + [
            f"channel {channel + 1}" for channel in range(6, dim)
        ]
    return [f"joint {joint + 1}" for joint in range(dim)]


def print_episode_summary(episodes):
    for episode in episodes:
        path = episode["path"]
        action = episode["action"]
        timestamps = episode["timestamps"]
        duration = timestamps[-1] - timestamps[0]
        cameras = ", ".join(episode["camera_names"]) or "no video"
        print(f"{path}: {len(action)} samples, {duration:.3f}s, cameras: {cameras}")


class PlaybackArm:
    class Jaw:
        def __init__(self, crtk_module, ral, operating_state_instance):
            self._utils = crtk_module.utils(
                class_instance=self,
                ral=ral,
                operating_state_instance=operating_state_instance,
            )
            self._utils.add_servo_jp()
            self._utils.add_move_jp()

    def __init__(self, crtk_module, ral):
        self._utils = crtk_module.utils(self, ral)
        self._utils.add_operating_state()
        self._utils.add_servo_jp()
        self._utils.add_move_jp()
        self.jaw = self.Jaw(
            crtk_module,
            ral.create_child("/jaw"),
            operating_state_instance=self,
        )


def move_to_start_pose(arm, start_pose):
    """Move the arm and jaw to a precomputed start pose and wait for both moves."""
    arm_position, jaw_position = start_pose
    arm.move_jp(np.asarray(arm_position, dtype=np.float32)).wait()
    arm.jaw.move_jp(np.asarray(jaw_position, dtype=np.float32)).wait()


class PlaybackStopped(Exception):
    pass


class ReplayViewer:
    """Tk window showing a recorded camera feed and synchronized data plots."""

    def __init__(self, window_seconds=5.0):
        import tkinter as tk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.tk = tk
        self.root = tk.Tk()
        self.root.title("HDF5 Episode Replay")
        self.root.geometry("1500x900")
        self.window_seconds = window_seconds
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        figure = Figure(figsize=(15, 9), constrained_layout=True)
        grid = figure.add_gridspec(3, 3, width_ratios=(1.1, 1.0, 1.0))
        self.video_ax = figure.add_subplot(grid[:, 0])
        self.position_ax = figure.add_subplot(grid[0, 1])
        self.action_ax = figure.add_subplot(grid[0, 2])
        self.velocity_ax = figure.add_subplot(grid[1, 1:])
        self.force_ax = figure.add_subplot(grid[2, 1:])
        self.video_ax.axis("off")
        self.video_ax.set_title("Recorded video")
        self.video_message = self.video_ax.text(
            0.5, 0.5, "Waiting for video",
            ha="center", va="center", transform=self.video_ax.transAxes,
        )
        self.position_ax.set_title("Observed state / qpos (rad)")
        self.action_ax.set_title("Action command (rad)")
        self.velocity_ax.set_title("Joint velocity (rad/s)")
        self.force_ax.set_title("Recorded force / torque")
        for axis in (
            self.position_ax, self.action_ax, self.velocity_ax, self.force_ax
        ):
            axis.set_xlabel("Episode time (s)")
            axis.grid(True, alpha=0.25)

        self.canvas = FigureCanvasTkAgg(figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.video_artist = None
        self.video_frame = None
        self.lines = {}
        self.plot_messages = {}

    def _close(self):
        self.closed = True
        self.root.destroy()

    def update(self, episode, index, image_dataset, camera_name):
        if self.closed:
            raise PlaybackStopped

        timestamps = episode["timestamps"]
        relative_time = timestamps - timestamps[0]
        current_time = relative_time[index]
        start = np.searchsorted(
            relative_time, max(0.0, current_time - self.window_seconds)
        )
        end = index + 1
        times = relative_time[start:end]

        image_frame = -1
        if image_dataset is not None:
            image_frame = int(
                np.searchsorted(episode["image_indices"], index, side="right") - 1
            )
        if image_dataset is not None and image_frame >= 0:
            image_key = (episode["path"], camera_name, image_frame)
            if self.video_frame != image_key:
                self.video_frame = image_key
                frame = image_dataset[image_frame]
                if (
                    episode["color_order"].startswith("bgr")
                    and frame.ndim == 3
                    and frame.shape[-1] >= 3
                ):
                    frame = frame.copy()
                    frame[..., :3] = frame[..., :3][..., 2::-1]
                if self.video_artist is None:
                    self.video_artist = self.video_ax.imshow(frame)
                else:
                    self.video_artist.set_data(frame)
                self.video_message.set_visible(False)
                self.video_ax.set_title(f"Recorded video: {camera_name}")
        else:
            self.video_message.set_text(
                "No camera footage in this episode"
                if image_dataset is None else "Waiting for first video frame"
            )
            self.video_message.set_visible(True)
            self.video_frame = None

        self._update_plot(
            "position", self.position_ax, episode["qpos"], times, start, end,
            labels=_joint_labels(episode["qpos"].shape[1])
            if episode["qpos"] is not None else [],
            ylabel="Position (rad)",
            unavailable="No joint-position data",
        )
        self._update_plot(
            "action", self.action_ax, episode["action"], times, start, end,
            labels=_joint_labels(episode["action"].shape[1]),
            ylabel="Commanded position (rad)",
            unavailable="No action data",
        )
        self._update_plot(
            "velocity", self.velocity_ax, episode["qvel"], times, start, end,
            labels=_joint_labels(episode["qvel"].shape[1])
            if episode["qvel"] is not None else [],
            ylabel="Velocity (rad/s)",
            unavailable="No joint-velocity data",
        )
        force = episode["force"]
        self._update_plot(
            "force", self.force_ax, force, times, start, end,
            labels=_force_labels(episode["force_name"], force.shape[1])
            if force is not None else [],
            ylabel=episode["force_name"] or "Force",
            unavailable="No force data",
        )
        right = max(current_time, 0.1)
        left = max(0.0, right - self.window_seconds)
        for axis in (
            self.position_ax, self.action_ax, self.velocity_ax, self.force_ax
        ):
            axis.set_xlim(left, right)

        self.root.title(
            f"{os.path.basename(episode['path'])} — "
            f"{index + 1}/{len(episode['action'])} ({current_time:.2f}s)"
        )
        self.canvas.draw_idle()
        self.root.update_idletasks()
        self.root.update()

    def _update_plot(self, key, axis, values, times, start, end,
                     labels, ylabel, unavailable):
        axis.set_ylabel(ylabel)
        if values is None:
            if key not in self.plot_messages:
                self.plot_messages[key] = axis.text(
                    0.5, 0.5, unavailable, ha="center", va="center",
                    transform=axis.transAxes,
                )
            return

        if key in self.plot_messages:
            self.plot_messages.pop(key).remove()

        lines = self.lines.get(key)
        if lines is None:
            lines = [
                axis.plot([], [], label=label, linewidth=1.0)[0]
                for label in labels
            ]
            self.lines[key] = lines
            axis.legend(loc="upper left", ncol=4, fontsize="small")

        for channel, line in enumerate(lines):
            line.set_data(times, values[start:end, channel])
        axis.relim()
        axis.autoscale_view(scalex=False, scaley=True)


def replay_episode(arm, episode, speed, viewer=None, camera=None):
    path = episode["path"]
    action = episode["action"]
    timestamps = episode["timestamps"]
    start = time.monotonic()
    timestamp_origin = timestamps[0]
    camera_name = camera
    if camera_name is None and episode["camera_names"]:
        camera_name = "left" if "left" in episode["camera_names"] else episode["camera_names"][0]

    with h5py.File(path, "r") as data_file:
        image_dataset = None
        if camera_name in episode["camera_names"]:
            image_dataset = data_file[f"observations/images/{camera_name}"]

        next_display = start
        for index, command in enumerate(action):
            deadline = start + (timestamps[index] - timestamp_origin) / speed
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            if viewer is not None and viewer.closed:
                raise PlaybackStopped
            if arm is not None:
                arm.servo_jp(np.asarray(command[:ARM_JOINTS], dtype=np.float32))
                arm.jaw.servo_jp(np.asarray(command[ARM_JOINTS:], dtype=np.float32))

            if viewer is not None and time.monotonic() >= next_display:
                viewer.update(episode, index, image_dataset, camera_name)
                next_display = time.monotonic() + 1.0 / 30.0

    final_command = action[-1]
    hold_until = time.monotonic() + 0.25
    if arm is not None:
        while time.monotonic() < hold_until:
            arm.servo_jp(np.asarray(final_command[:ARM_JOINTS], dtype=np.float32))
            arm.jaw.servo_jp(np.asarray(final_command[ARM_JOINTS:], dtype=np.float32))
            time.sleep(1.0 / 30.0)

    print(f"Finished {os.path.basename(path)} ({len(action)} samples)")


def check_connections(ral, timeout_sec=5.0):
    if not hasattr(ral, "check_connections"):
        return
    try:
        ral.check_connections(timeout_sec)
    except TypeError:
        try:
            ral.check_connections(timeout=timeout_sec)
        except TypeError:
            ral.check_connections()


def replay_all(crtk_module, ral, episodes, speed, psm, viewer, camera, start_pose):
    if ral is not None and hasattr(ral, "check_connections"):
        check_connections(ral)

    arm = PlaybackArm(crtk_module, ral.create_child(psm)) if ral is not None else None
    if arm is not None and start_pose is None:
        raise ValueError("A recorded start pose is required for robot playback")

    for episode in episodes:
        if arm is not None:
            input(
                f"Ready to move to the mean recorded start pose before "
                f"{os.path.basename(episode['path'])}. Verify the arm is enabled "
                "and the motion path is clear, then press Enter (Ctrl+C to stop): "
            )
            move_to_start_pose(arm, start_pose)
        try:
            replay_episode(arm, episode, speed, viewer, camera)
        except PlaybackStopped:
            print("Visualization window closed; stopping replay.")
            break
    if viewer is not None and not viewer.closed:
        viewer.root.destroy()


def main():
    parser = argparse.ArgumentParser(
        description="Replay episodes recorded by the CIS2 dVRK data recorder."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=(
            "/home/vkamath7/cis2_haptics/"
            "CIS2_Haptics_Enhanced_Imitation_Learning/"
            "act_dvrk/data_recording/dvrk_dataset"
        ),
        help="Directory containing episode_*.hdf5 files",
    )
    parser.add_argument("--psm", choices=("PSM1", "PSM2", "PSM3"), default="PSM2")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed multiplier relative to recorded timestamps")
    parser.add_argument("--execute", action="store_true",
                        help="Send commands to the robot (default: validate and list only)")
    parser.add_argument("--visualize", action="store_true",
                        help="Play episodes in a window with video, joint, and force plots")
    parser.add_argument("--camera", default=None,
                        help="Camera to display (default: left, or first available)")
    crtk_module = None
    argv = sys.argv
    if "--execute" in argv:
        import crtk as crtk_module
        argv = crtk_module.ral.parse_argv(argv)
    args = parser.parse_args(argv[1:])

    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be a finite number greater than zero")

    try:
        episodes = load_episodes(args.input_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Found {len(episodes)} episode(s):")
    print_episode_summary(episodes)
    if not args.execute and not args.visualize:
        print("Dry run: no robot commands sent. Use --visualize to view playback.")
        return

    if args.camera and not any(args.camera in episode["camera_names"] for episode in episodes):
        parser.error(f"Camera '{args.camera}' is not present in any episode")

    start_pose = None
    if args.execute:
        try:
            start_pose = load_start_pose_from_episode(args.input_dir)
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load a start pose: {exc}")
        print(
            "Mean recorded start pose: "
            f"arm={np.round(start_pose[0], 4).tolist()}, "
            f"jaw={np.round(start_pose[1], 4).tolist()}"
        )
        confirmation = input(
            "WARNING: this will move the robot to the mean recorded start pose and "
            "then through the recorded trajectories. Type REPLAY to continue: "
        )
        if confirmation != "REPLAY":
            print("Playback cancelled.")
            return

    viewer = ReplayViewer() if args.execute or args.visualize else None
    if args.execute:
        ral = crtk_module.ral("hdf5_episode_replay")
        ral.spin_and_execute(
            lambda: replay_all(
                crtk_module, ral, episodes, args.speed, args.psm, viewer, args.camera,
                start_pose,
            )
        )
    else:
        replay_all(
            None, None, episodes, args.speed, args.psm, viewer, args.camera, start_pose
        )


if __name__ == "__main__":
    main()
