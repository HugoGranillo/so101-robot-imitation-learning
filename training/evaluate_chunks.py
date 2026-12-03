#inspect future action chunks predicted by the trained ACT policy

import torch
import numpy as np
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

#locate the project directory
ROOT = Path(__file__).resolve().parents[1]

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

#load the recorded demonstration dataset
dataset = LeRobotDataset(
    repo_id="local/finaldatav1",
    root=ROOT / "datasets/finaldatav1",
    episodes=[0],
    video_backend="pyav",
)

FRAMES = [0, 50, 100, 150, 220, 250]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

samples = {i: dataset[i] for i in FRAMES}

np.set_printoptions(precision=2, suppress=True)

for checkpoint in ["075000"]:

    model_path = (
        ROOT / "outputs/act_test/checkpoints"
        / checkpoint / "pretrained_model"
    )

    print("\n" + "=" * 60)
    print("CHECKPOINT:", checkpoint)
    print("DEVICE:", DEVICE)
    print("=" * 60)

    #load the checkpoint being evaluated
    policy = ACTPolicy.from_pretrained(model_path)
    policy.to(DEVICE)
    #disable training behavior during evaluation
    policy.eval()

    #load the checkpoint observation and action processors
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(model_path),
        preprocessor_overrides={
            "device_processor": {"device": DEVICE}
        },
    )

    errors = []

    for frame in FRAMES:

        sample = samples[frame]

        observation = {
            "observation.state":
                sample["observation.state"].clone(),
            "observation.images.wrist":
                sample["observation.images.wrist"].clone(),
            "observation.images.front":
                sample["observation.images.front"].clone(),
        }

        #clear previous actions before evaluating a new observation
        policy.reset()

        #evaluate the model without calculating gradients
        with torch.inference_mode():
            processed = preprocessor(observation)
            #predict a sequence of future joint actions
            chunk = policy.predict_action_chunk(processed)

            print("\nPREDICTED ACTION CHUNK:")

            for offset in [0, 10, 25, 50, 75, 99]:
                if offset < chunk.shape[1]:
                    pred = postprocessor(chunk[:, offset])
                    print(
                        "OFFSET", offset,
                        pred.cpu().numpy().reshape(-1)
                    )

            prediction = postprocessor(chunk[:, 0])

        predicted = prediction.cpu().numpy().reshape(-1)
        actual = sample["action"].cpu().numpy()
        state = sample["observation.state"].cpu().numpy()

        error = np.abs(predicted - actual)
        errors.append(error)

        print(f"\nFRAME {frame}")
        print("CURRENT STATE:  ", state)
        print("RECORDED ACTION:", actual)
        print("AI PREDICTION:  ", predicted)
        print("ABSOLUTE ERROR: ", error)

    errors = np.array(errors)

    print("\nAVERAGE ERROR BY JOINT:")

    for joint, error in zip(JOINTS, errors.mean(axis=0)):
        print(f"{joint:16s}: {error:.2f}")

    del policy, preprocessor, postprocessor

    if DEVICE == "mps":
        torch.mps.empty_cache()

print("\nEvaluation completed.")
