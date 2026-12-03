import os
import time
import cv2
import numpy as np
import torch

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

MODEL = os.environ.get("ACT_MODEL_PATH", "./model")
PORT = os.environ["ROBOT_PORT"]

WRIST = os.environ["WRIST_CAMERA"]
FRONT = os.environ["FRONT_CAMERA"]

JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

robot = SO101Follower(
    SO101FollowerConfig(
        port=PORT,
        id=os.environ.get("ROBOT_ID", "my_awesome_follower_arm"),
        max_relative_target=4.0,
        position_p_coefficient=17,
        cameras={
            "wrist": OpenCVCameraConfig(
                index_or_path=WRIST, width=640, height=480, fps=30,
                fourcc="MJPG"
            ),
            "front": OpenCVCameraConfig(
                index_or_path=FRONT, width=640, height=480, fps=30,
                fourcc="MJPG"
            ),
        },
    )
)


import csv
from pathlib import Path
from datetime import datetime

record_dir = Path.home() / "robot_recordings" / datetime.now().strftime("%Y%m%d_%H%M%S")
record_dir.mkdir(parents=True, exist_ok=True)

writers = {}
last_record = 0

trajectory = open(record_dir / "trajectory.csv", "w")
csv_writer = csv.writer(trajectory)

csv_writer.writerow([
    "timestamp", "shoulder_pan", "shoulder_lift",
    "elbow_flex", "wrist_flex", "wrist_roll", "gripper"
])

def record_observation(obs):
    global last_record

    now = time.monotonic()

    csv_writer.writerow(
        [now - start_time] + [obs[j] for j in JOINTS]
    )

    if now - last_record < 0.1:
        return

    last_record = now

    for camera in ["front", "wrist"]:
        frame = obs[camera]
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        if camera not in writers:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(record_dir / f"{camera}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10,
                (w, h)
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Cannot record {camera}")
            writers[camera] = writer

        writers[camera].write(frame)

print("Loading ACT model...")
policy = ACTPolicy.from_pretrained(MODEL)
policy.eval()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=MODEL,
)

try:
    robot.connect()
    if input("Type RUN to activate ACT: ") != "RUN":
        raise SystemExit("Cancelled")

    policy.reset()
    start_time = time.monotonic()
    recovery_used = False
    previous_target = None
    for step in range(900):
        if time.monotonic() - start_time >= 120:
            print('120-second limit reached')
            break
        print(f"\nACTION {step + 1}/900")
        obs = robot.get_observation()
        record_observation(obs)

        state = np.array([obs[j] for j in JOINTS], dtype=np.float32)

        wrist = obs["wrist"].copy()
        h, w = wrist.shape[:2]

        matrix = cv2.getRotationMatrix2D(
            (w / 2, h / 2), 0, 0.5
        )

        wrist = cv2.warpAffine(
            wrist, matrix, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )

        observation = {
            "observation.state": torch.from_numpy(state),
            "observation.images.wrist": torch.from_numpy(
                wrist
            ).permute(2, 0, 1).float() / 255.0,
            "observation.images.front": torch.from_numpy(
                obs["front"].copy()
            ).permute(2, 0, 1).float() / 255.0,
        }

        with torch.inference_mode():
            processed = preprocessor(observation)
            prediction = policy.select_action(processed)
            action = postprocessor(prediction)

        target = action.detach().cpu().numpy().reshape(-1)

        if len(target) != 6 or not np.isfinite(target).all():
            raise ValueError("Invalid ACT prediction")

        # Smooth arm predictions without changing gripper control.
        target = target.copy()

        if previous_target is not None:
            target[:5] = (
                0.85 * target[:5]
                + 0.15 * previous_target[:5]
            )

        previous_target = target.copy()


        # Apply joint-specific limits to position changes.
        limits = np.array([2., 4., 4., 2., 2., 2.])
        # Synchronize shoulder and elbow during approach.
        for retry in range(30):
            if time.monotonic() - start_time >= 120:
                raise TimeoutError("Runtime limit reached")

            delta = target - state
            error = np.abs(delta[:3])

            if np.all(error <= np.array([5., 6., 5.])):
                break

            # Preserve proportional joint movement.
            ratio = max(
                1.0,
                np.max(np.abs(delta[:3]) / limits[:3])
            )

            hold = state.copy()
            hold[:3] += delta[:3] / ratio
            hold[3:5] += np.clip(
                delta[3:5], -limits[3:5], limits[3:5]
            )

            # Allow opening, but delay closing.
            hold[5] += np.clip(delta[5], 0.0, 2.0)

            robot.send_action(
                dict(zip(JOINTS, hold.tolist()))
            )

            print("APPROACH SYNC:", error.round(2))
            time.sleep(0.05)

            obs = robot.get_observation()
            record_observation(obs)
            state = np.array(
                [obs[j] for j in JOINTS],
                dtype=np.float32
            )

        if np.any(np.abs(target[:3] - state[:3]) > np.array([5., 6., 5.])):
            if not recovery_used:
                recovery_used = True
                print("Alignment stalled. Refreshing ACT prediction.")
                policy.reset()
                previous_target = None
                continue

            print("Approach alignment timeout; stopping.")
            print("FINAL STATE:", state)
            print("FINAL TARGET:", target)
            for register in [
                "Present_Load",
                "Present_Current",
                "Present_Temperature",
                "Present_Voltage",
            ]:
                try:
                    print(register, robot.bus.read(
                        register, "shoulder_lift",
                        normalize=False
                    ))
                except Exception as e:
                    print(register, str(e))
            break

        # Allow the gripper to finish closing before transport.
        if target[5] < 6 and state[5] > 10:
            hold_pose = state.copy()

            for attempt in range(10):
                if time.monotonic() - start_time >= 120:
                    raise TimeoutError("Runtime limit reached")

                if state[5] <= target[5] + 2:
                    break

                hold = hold_pose.copy()
                hold[5] = state[5] + np.clip(
                    target[5] - state[5], -2.0, 0.0
                )

                robot.send_action(
                    dict(zip(JOINTS, hold.tolist()))
                )

                print("GRIPPER SYNC:", state[5], target[5])
                time.sleep(0.05)

                obs = robot.get_observation()
                record_observation(obs)
                state = np.array(
                    [obs[j] for j in JOINTS],
                    dtype=np.float32
                )

                if attempt >= 2 and abs(state[5] - hold[5]) > 1.9:
                    print("Gripper resistance detected")
                    break

        safe_target = state + np.clip(target - state, -limits, limits)

        print("CURRENT:", state)
        print("PREDICTED:", target)
        print("LIMITED TARGET:", safe_target)

        confirmation = "MOVE"
        if confirmation != "MOVE":
            print("Cancelled.")
        else:
            robot.send_action(dict(zip(JOINTS, safe_target.tolist())))
            print("ACTION SENT")
            time.sleep(0.05)

finally:
    for writer in writers.values():
        writer.release()
    trajectory.close()
    print('Recordings saved to:', record_dir)
    if robot.is_connected:
        robot.disconnect()
    print("Robot disconnected.")
