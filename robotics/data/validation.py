import numpy as np
from pathlib import Path

from robotics.data.collection import OBSERVATION_KEYS
from robotics.simulations.environment import build_environment, load_source_model

import json
import robotics_cpp

def validate_episode(episode_folder,tolerance =1e-6):
    episode_folder =Path(episode_folder)
    obs_folder =episode_folder / "observations"

    states=np.load(obs_folder / "states.npy")

    recorded = {name:np.load(obs_folder/ f"{name}.npy") for name in OBSERVATION_KEYS}

    errors = {name:[] for name in OBSERVATION_KEYS}

    #validation observation length

    for name,values in recorded.items():
        if len(states)!=len(values):
            raise ValueError(f"Observinf length mismatch in : {name}")

    env =build_environment(has_renderer=False)

    try:
        load_source_model(env,episode_folder / "model.xml")

        for t,state in enumerate(states):
            env.sim.set_state_from_flattened(state)
            env.sim.forward()

            obs=env._get_observations(force_update=True)

            for name,key in OBSERVATION_KEYS.items():
                actual =recorded[name][t]
                reconstructed =np.asarray(obs[key])

                if actual.shape != reconstructed.shape:
                    raise ValueError(f"Observation shape mismatch in {name} at timestep {t}")

                if name.endswith("_orientations"):
                    error=min(np.linalg.norm(actual-reconstructed),np.linalg.norm(actual+reconstructed))
                else:
                    error =np.linalg.norm(actual-reconstructed)
                errors[name].append(error)
    finally:
        env.close()

    #Report Generation
    # 
    results={}
    print("\n--- Observation Fidelity ---")
    print("Episode:", episode_folder.name)
    print("Total states:", len(states))
    print("Tolerance:", tolerance)

    for name,values in errors.items():
        values = np.asarray(values)
        results[name] = {
            "max_error": np.max(values),
            "mean_error": np.mean(values),
            "std_error": np.std(values),
            "worst_timestep":int(values.argmax()),
            "passed":bool(np.all(values<=tolerance))
        }
        print(f"\n{name}")
        print("Mean error:", values.mean())
        print("Maximum error:", values.max())
        print("PASS:", results[name]["passed"])

    overall_pass = all(result["passed"] for result in results.values())

    print("\nOverall PASS:", overall_pass)

    return {
        "episode": episode_folder.name,
        "num_states": len(states),
        "tolerance": tolerance,
        "observations": results,
        "passed": overall_pass
        }

##############################################function to validate the structure of the dataset and its metadata########################################
def validate_dataset_structure(episode_folder):

    episode_folder = Path(episode_folder)
    obs_folder = episode_folder / "observations"

    # Load metadata

    with (episode_folder / "metadata.json").open() as f:
        metadata = json.load(f)

    # Load dataset

    states = np.load(obs_folder / "states.npy")
    actions = np.load(obs_folder / "actions.npy")
    steps = np.load(obs_folder / "state_steps.npy")

    with np.load(episode_folder / "images.npz") as data:
        images = data["images"]

    camera_steps = np.load(
        episode_folder / "camera_steps.npy"
    )

    dimensions = {
        "joint_positions": 7,
        "joint_velocities": 7,
        "gripper_positions": 2,
        "gripper_velocities": 2,
        "eef_positions": 3,
        "eef_orientations": 4,
        "object_positions": 3,
        "object_orientations": 4
    }

    observations = {
        name: np.load(obs_folder / f"{name}.npy")
        for name in dimensions
    }

    checks = {}

    # Core C++ validation

    checks["state_action_alignment"] = bool(
        robotics_cpp.validate_action_state_alignment(
            states, actions
        )
    )

    checks["sequential_state_steps"] = bool(
        robotics_cpp.validate_steps(steps)
    )

    checks["state_step_count"] = (
        len(steps) == len(states)
    )

    checks["camera_alignment"] = bool(
        robotics_cpp.validate_camera_obs(
            states, images, camera_steps
        )
    )

    # Shape validation

    checks["state_dimensions"] = (
        states.shape == (len(states), 71)
    )

    checks["action_dimensions"] = (
        actions.shape == (len(actions), 7)
    )

    for name, dimension in dimensions.items():

        checks[f"{name}_shape"] = (
            observations[name].shape ==
            (len(states), dimension)
        )

    # Numerical validation

    arrays = {
        "states": states,
        "actions": actions,
        **observations
    }

    checks["finite_values"] = all(
        np.isfinite(values).all()
        for values in arrays.values()
    )

    checks["action_bounds"] = bool(
        np.all(actions >= -1.000001) and
        np.all(actions <= 1.000001)
    )

    # RGB validation

    checks["rgb_dtype"] = (
        images.dtype == np.uint8
    )

    checks["rgb_shape"] = (
        images.shape[1:] ==
        tuple(metadata["image_shape"])
    )

    interval = metadata["camera_capture_interval"]

    if interval < 1:
        raise ValueError("Invalid camera interval")

    expected_camera_steps = np.arange(
        0,
        len(states),
        interval,
        dtype=np.int64
    )

    checks["camera_sampling"] = np.array_equal(
        camera_steps,
        expected_camera_steps
    )

    # Metadata validation

    checks["metadata_state_count"] = (
        metadata["num_states"] == len(states)
    )

    checks["metadata_action_count"] = (
        metadata["num_actions"] == len(actions)
    )

    checks["metadata_image_count"] = (
        metadata["num_images"] == len(images)
    )

    checks["metadata_duration"] = bool(
        np.isclose(
            metadata["duration_seconds"],
            len(actions) / metadata["control_frequency"]
        )
    )

    checks["metadata_camera_frequency"] = bool(
        np.isclose(
            metadata["camera_frequency"],
            metadata["control_frequency"] / interval
        )
    )

    checks["images_recorded"] = (
        metadata["images_recorded"] is True
    )

    checks["dataset_status"] = (
        metadata["dataset_status"] == "rgb_generated"
    )

    # Model validation

    xml_path = episode_folder / "model.xml"

    checks["model_xml"] = (
        xml_path.is_file() and
        xml_path.stat().st_size > 0
    )

    # Final report

    print("\n--- Dataset Structural Validation ---")
    print("Episode:", episode_folder.name)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name:32s}: {status}")

    overall_pass = all(checks.values())

    print("\nTotal checks:", len(checks))
    print("Passed:", sum(checks.values()))
    print("Failed:", len(checks) - sum(checks.values()))
    print("Overall PASS:", overall_pass)

    return {
        "episode": episode_folder.name,
        "checks": {
            name: bool(passed)
            for name, passed in checks.items()
        },
        "passed": overall_pass
    }