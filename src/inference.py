#run the trained ACT policy on the physical SO101 robot

import os
import time
import cv2
import numpy as np
import torch

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

#load the model path from the environment
MODEL = os.environ.get("ACT_MODEL_PATH", "./model")
#get the serial port used by the follower arm
PORT = os.environ["ROBOT_PORT"]

#get the wrist camera device
WRIST = os.environ["WRIST_CAMERA"]
#get the front camera device
FRONT = os.environ["FRONT_CAMERA"]

#define the order of the six robot joints
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

#configure the follower arm and both cameras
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

print("Loading ACT model...")
#load the trained ACT checkpoint
policy = ACTPolicy.from_pretrained(MODEL)
#disable training behavior during inference
policy.eval()

#load the observation and action processors
preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=MODEL,
)

try:
    #connect to the robot and cameras
    robot.connect()
    #wait for confirmation before starting movement
    if input("Type RUN to activate ACT: ") != "RUN":
        raise SystemExit("Cancelled")

    #clear the queued ACT actions
    policy.reset()
    #track the total execution time
    start_time = time.monotonic()
    #allow one recovery attempt if alignment fails
    recovery_used = False
    #limit the number of policy actions
    for step in range(900):
        #stop when the execution time limit is reached
        if time.monotonic() - start_time >= 120:
            print('120-second limit reached')
            break
        print(f"\nACTION {step + 1}/900")
        #read the current joint positions and camera images
        obs = robot.get_observation()

        state = np.array([obs[j] for j in JOINTS], dtype=np.float32)

        #copy the wrist image before modifying it
        wrist = obs["wrist"].copy()
        h, w = wrist.shape[:2]

        #scale down the wrist image to better match the training observations
        matrix = cv2.getRotationMatrix2D(
            (w / 2, h / 2), 0, 0.5
        )

        #apply the wrist camera transformation
        wrist = cv2.warpAffine(
            wrist, matrix, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )

        #convert the robot observations into model input tensors
        observation = {
            "observation.state": torch.from_numpy(state),
            "observation.images.wrist": torch.from_numpy(
                wrist
            ).permute(2, 0, 1).float() / 255.0,
            "observation.images.front": torch.from_numpy(
                obs["front"].copy()
            ).permute(2, 0, 1).float() / 255.0,
        }

        #run the model without calculating gradients
        with torch.inference_mode():
            #prepare and normalize the observations
            processed = preprocessor(observation)
            #get the next action from the ACT policy
            prediction = policy.select_action(processed)
            #convert the prediction back into robot joint coordinates
            action = postprocessor(prediction)

        #convert the predicted action into a numpy array
        target = action.detach().cpu().numpy().reshape(-1)

        #reject invalid joint predictions
        if len(target) != 6 or not np.isfinite(target).all():
            raise ValueError("Invalid ACT prediction")

        #apply individual movement limits to each joint
        limits = np.array([2., 4., 4., 2., 2., 2.])
        #synchronize the shoulder and elbow during approach
        for retry in range(30):
            #stop when the execution time limit is reached
            if time.monotonic() - start_time >= 120:
                raise TimeoutError("Runtime limit reached")

            #calculate the difference between the predicted and actual positions
            delta = target - state
            #measure the alignment error of the first three joints
            error = np.abs(delta[:3])

            #continue once the joints are within the alignment tolerance
            if np.all(error <= np.array([5., 6., 5.])):
                break

            #preserve proportional joint movement
            ratio = max(
                1.0,
                np.max(np.abs(delta[:3]) / limits[:3])
            )

            #start the correction from the current robot position
            hold = state.copy()
            hold[:3] += delta[:3] / ratio
            hold[3:5] += np.clip(
                delta[3:5], -limits[3:5], limits[3:5]
            )

            #allow opening but delay closing
            hold[5] += np.clip(delta[5], 0.0, 2.0)

            robot.send_action(
                dict(zip(JOINTS, hold.tolist()))
            )

            print("APPROACH SYNC:", error.round(2))
            time.sleep(0.05)

            #read the current joint positions and camera images
            obs = robot.get_observation()
            state = np.array(
                [obs[j] for j in JOINTS],
                dtype=np.float32
            )

        #check whether the alignment correction failed
        if np.any(np.abs(target[:3] - state[:3]) > np.array([5., 6., 5.])):
            #allow the model to refresh its prediction once
            if not recovery_used:
                recovery_used = True
                print("Alignment stalled. Refreshing ACT prediction.")
                #clear the queued ACT actions
                policy.reset()
                continue

            #stop execution if alignment still fails
            print("Approach alignment timeout; stopping.")
            print("FINAL STATE:", state)
            print("FINAL TARGET:", target)
            #read motor diagnostics to investigate the alignment failure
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

        #finish closing the gripper before transport
        if target[5] < 6 and state[5] > 10:
            #keep the arm stationary while closing the gripper
            hold_pose = state.copy()

            #limit the number of gripper correction attempts
            for attempt in range(10):
                #stop when the execution time limit is reached
                if time.monotonic() - start_time >= 120:
                    raise TimeoutError("Runtime limit reached")

                #stop correcting once the gripper is close enough to its target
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

                #read the current joint positions and camera images
                obs = robot.get_observation()
                state = np.array(
                    [obs[j] for j in JOINTS],
                    dtype=np.float32
                )

                #check for possible resistance during gripper closure
                if attempt >= 2 and abs(state[5] - hold[5]) > 1.9:
                    print("Gripper resistance detected")
                    break

        #limit the final action relative to the current joint positions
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

#release resources when execution ends
finally:
    if robot.is_connected:
        #disconnect the robot and cameras
        robot.disconnect()
    print("Robot disconnected.")
