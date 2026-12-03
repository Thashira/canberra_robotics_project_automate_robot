import argparse
import json
from pathlib import Path

import numpy as np
import torch
import mujoco

from robotics.models.vam.model import VAM
from robotics.training.vam.normalization import StateNormalizer
from robotics.simulations.environment import build_environment


STATE_KEYS = [
    "robot0_joint_pos",
    "robot0_joint_vel",
    "robot0_gripper_qpos",
    "robot0_gripper_qvel",
    "robot0_eef_pos",
    "robot0_eef_quat"
]


def load_policy(run_directory, device):

    run_directory = Path(run_directory)

    checkpoint = torch.load(
        run_directory / "best.pt",
        map_location="cpu",
        weights_only=True
    )

    model = VAM()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    normalizer = StateNormalizer()

    normalizer.load(
        run_directory / "normalization.npz"
    )

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])
    print("Inference device:", device)

    return model, normalizer

def get_observation(env, renderer):

    env.sim.forward()

    obs = env._get_observations(
        force_update=True
    )

    state = np.concatenate([
        np.asarray(obs[key]).reshape(-1)
        for key in STATE_KEYS
    ]).astype(np.float32)

    renderer.update_scene(
        env.sim.data._data,
        camera="agentview"
    )

    image = renderer.render().copy()

    if state.shape != (25,):
        raise ValueError("Invalid robot state shape")

    if image.shape != (128, 128, 3):
        raise ValueError("Invalid image shape")

    return image, state

@torch.inference_mode()
def predict(model, normalizer, image, state, device):

    image = (
        torch.from_numpy(image)
        .permute(2, 0, 1)
        .float() / 255.0
    )

    state = normalizer.transform(state)

    image = image.contiguous().unsqueeze(0).to(device)

    state = torch.from_numpy(state).unsqueeze(0).to(device)

    actions = model.PredictActions(image, state)

    actions = actions[0].float().cpu().numpy()

    if actions.shape != (8, 7):
        raise ValueError("Invalid predicted action shape")

    if not np.isfinite(actions).all():
        raise ValueError("Non-finite predicted actions")

    if np.any(np.abs(actions[:, :6]) > 1):
        raise ValueError("Motion action out of bounds")

    if not np.isin(actions[:, -1], [-1, 1]).all():
        raise ValueError("Invalid gripper command")

    return actions

def rollout(args):

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, normalizer = load_policy(
        args.run, device
    )

    env = build_environment(
        has_renderer=args.view
    )

    renderer = None

    executed_actions = []
    predicted_chunks = []
    planning_steps = []
    observed_states = []
    observed_images = []

    step = 0
    success = False
    done = False
    total_reward = 0.0

    try:

        env.reset()

        if env.action_dim != 7:
            raise ValueError("Environment action dimension mismatch")

        if env.control_freq != 20:
            raise ValueError("Control frequency mismatch")

        renderer = mujoco.Renderer(
            env.sim.model._model,
            height=128,
            width=128
        )

        print("\n=== VAM ROLLOUT STARTED ===")

        while step < args.max_steps and not success and not done:

            image, state = get_observation(
                env, renderer
            )

            actions = predict(
                model,
                normalizer,
                image,
                state,
                device
            )

            planning_steps.append(step)
            predicted_chunks.append(actions.copy())

            observed_images.append(image)
            observed_states.append(state)

            # Execute only the first four predicted actions

            for action in actions[:4]:

                if step >= args.max_steps:
                    break

                _, reward, done, info = env.step(action)

                executed_actions.append(action.copy())

                total_reward += float(reward)
                step += 1

                if args.view:
                    env.render()

                success = bool(env._check_success())

                if success or done:
                    break

            if step % 100 == 0 or success:

                print(
                    f"Step: {step} | "
                    f"Predictions: {len(predicted_chunks)} | "
                    f"Success: {success}"
                )

    finally:

        if renderer is not None:
            renderer.close()

        env.close()

    output = Path(args.output)

    output.mkdir(parents=True, exist_ok=False)

    np.savez_compressed(
        output / "trajectory.npz",
        executed_actions=np.asarray(executed_actions),
        predicted_chunks=np.asarray(predicted_chunks),
        planning_steps=np.asarray(planning_steps),
        states=np.asarray(observed_states),
        images=np.asarray(observed_images)
    )

    results = {
        "checkpoint": str(Path(args.run) / "best.pt"),
        "success": success,
        "environment_done": bool(done),
        "executed_steps": step,
        "prediction_calls": len(predicted_chunks),
        "simulated_duration": step / 20,
        "total_reward": total_reward,
        "prediction_horizon": 8,
        "execution_horizon": 4,
        "seed": args.seed
    }

    with open(output / "results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\n=== ROLLOUT RESULTS ===")
    print(json.dumps(results, indent=4))

    print("\nSimulation Inference Pipeline: COMPLETE")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--view", action="store_true")

    args = parser.parse_args()

    if args.max_steps < 1:
        parser.error("max-steps must be positive")

    if Path(args.output).exists():
        parser.error("Output directory already exists")

    rollout(args)