# Autonomous Robotic Manipulation Using Imitation Learning

![Python](https://img.shields.io/badge/Python-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8)
![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi-A22846)
![LeRobot](https://img.shields.io/badge/LeRobot-Imitation_Learning-yellow)

An end-to-end robotic manipulation system using Action Chunking Transformer (ACT) and dual-camera visual observations to perform autonomous pick-and-place tasks on a physical SO-101 robotic arm.

Developed at Loyola University Chicago.

## Demonstration

![Autonomous Pick and Place](assets/demo.gif)

**Left:** External camera | **Right:** Wrist-mounted camera

The robot autonomously approaches an object, grasps it, transports it to a target location, releases it, and returns toward its initial position.

Video playback does not necessarily represent real-time execution speed.

- [Front camera recording](demos/front.mp4)
- [Wrist camera recording](demos/wrist.mp4)
- [Recorded joint trajectory](results/trajectory.csv)

## Project Highlights

| Metric | Value |
|---|---:|
| Teleoperated demonstrations | 100 |
| Training frames | 31,547 |
| Dataset frequency | 30 FPS |
| Deployed checkpoint | 75,000 steps |
| Camera inputs | 2 |
| Camera resolution | 640 x 480 |
| Joint state dimensions | 6 |
| Action chunk size | 100 |

## System Architecture

    Human Teleoperation
            |
    SO-101 Leader and Follower
            |
    Demonstration Dataset
            |
    ACT Policy Training (Apple Silicon MPS)
            |
    Trained ACT Model
            |
    Dual Cameras + Joint State Feedback
            |
    ACT Inference (Raspberry Pi CPU)
            |
    Custom Motion Controller
            |
    Physical Robot Execution
            |
    Video and Trajectory Recording

## Hardware

- SO-101 leader and follower robotic arms
- Feetech serial bus servomotors
- Raspberry Pi
- External USB camera
- Wrist-mounted USB camera
- Apple Silicon Mac

## Machine Learning Pipeline

The system uses imitation learning to learn robotic manipulation from human demonstrations rather than manually programming the entire pick-and-place trajectory.

The ACT policy receives:

- Six-dimensional robot joint state
- Front camera RGB observation
- Wrist camera RGB observation

The model predicts chunks of future joint-position actions, which are executed through a custom motion controller.

## Training Configuration

| Parameter | Value |
|---|---|
| Architecture | Action Chunking Transformer |
| Vision backbone | ResNet-18 |
| Transformer dimension | 512 |
| Attention heads | 8 |
| Encoder layers | 4 |
| Decoder layers | 1 |
| VAE latent dimension | 32 |
| Action chunk size | 100 |
| Optimizer | AdamW |
| Learning rate | 1e-5 |
| Batch size | 2 |
| Training backend | PyTorch MPS |
| Deployment backend | CPU |

Training was originally configured for 100,000 steps. The physical demonstration uses the saved 75,000-step checkpoint.

## Custom Motion Controller

Direct execution of learned actions introduced physical tracking errors, abrupt movements, and unreliable grasping.

A custom control layer was implemented alongside the ACT policy to improve physical execution.

### Joint Synchronization

Coordinates shoulder and elbow movements using proportional position corrections to reduce joint alignment errors.

### Action Smoothing

The recording-enabled controller applies an exponential moving average to the five arm joints:

    smoothed_target = 0.85 * new_target + 0.15 * previous_target

Gripper predictions are excluded from smoothing to preserve grasp responsiveness.

### Gripper Synchronization

Temporarily holds the arm position while the gripper closes, reducing premature transport before grasp completion.

### Execution Constraints and Recovery

- Joint-specific relative position limits
- Alignment tolerance checks
- Gripper resistance detection heuristic
- Policy reset following an alignment stall
- Bounded retry loops
- Maximum execution duration

These mechanisms are not a substitute for hardware safety systems.

## Model Evaluation

The 20,000-step and 75,000-step checkpoints were compared using nine sampled frames from a recorded training episode.

| Checkpoint | Mean Absolute Action Error |
|---|---:|
| 20,000 steps | 3.01 |
| 75,000 steps | 2.29 |

The later checkpoint achieved approximately 24% lower mean absolute action error on these sampled observations.

This is an exploratory in-dataset comparison, not a held-out evaluation or a formal measure of generalization. The aggregate error combines joint coordinates with different physical units.

## Repository Structure

    assets/       Animated demonstration
    demos/        Front and wrist camera recordings
    src/          Robot inference and motion control
    training/     Model configuration and evaluation scripts
    results/      Evaluation logs and recorded trajectories

## Deployment

The inference scripts require a compatible LeRobot installation, a trained ACT checkpoint, a calibrated SO-101 follower, and two configured cameras.

Configure the hardware using environment variables:

    export ACT_MODEL_PATH="/path/to/pretrained_model"
    export ROBOT_PORT="/dev/serial/by-id/your-robot"
    export WRIST_CAMERA="/dev/v4l/by-id/your-wrist-camera"
    export FRONT_CAMERA="/dev/v4l/by-id/your-front-camera"
    export ROBOT_ID="my_awesome_follower_arm"

For Raspberry Pi deployment, the checkpoint and its processors must be configured for CPU inference.

Run the recording-enabled inference controller:

    python src/inference_recording.py

Type RUN when prompted, after verifying calibration, camera alignment, and workspace clearance.

The model weights and full training dataset are not currently included in this repository.

## Limitations

- Residual mechanical trembling during movement
- Variable placement accuracy
- Sensitivity to camera positioning and calibration
- CPU inference latency
- No formal physical task success-rate measurement
- Portable configuration not yet validated on other hardware

## Future Improvements

- Improved trajectory interpolation and motion smoothing
- Automated bidirectional pick-and-place
- Larger and more diverse demonstration datasets
- Held-out evaluation and repeated physical trials
- Faster edge inference
- Model and dataset publication

## Technologies

Python, PyTorch, LeRobot, ACT, Transformers, OpenCV, NumPy, Raspberry Pi, Apple Silicon MPS, FFmpeg, and Git.

## Acknowledgments

This project builds on the open-source LeRobot framework and the Action Chunking Transformer architecture.

- [LeRobot](https://github.com/huggingface/lerobot)
- [ACT Implementation](https://github.com/tonyzhaozh/act)
- [ACT Research Paper](https://arxiv.org/abs/2304.13705)

It was a collaborative graduate robotics project. My teammates and I worked together on the initial research, physical assembly, Raspberry Pi setup, and collection of 100 training demonstrations.

My primary responsibility was the machine learning and autonomous control pipeline. I trained the ACT model, evaluated different checkpoints, deployed the model on the Raspberry Pi, and developed additional control algorithms to address joint synchronization, gripper coordination, and motion stability.

The final system successfully performed the pick-and-place task autonomously, without human intervention during execution.


## Software Environment

The training and evaluation environment used Python 3.12.14.

The requirements.txt file documents the primary dependencies
from the Apple Silicon development environment. Raspberry Pi
deployment may require platform-specific dependency versions.

