import json
from pathlib import Path

import mujoco
import numpy as np
import robotics_cpp

from robotics.simulations.environment import (
    build_environment,
    load_source_model
)


def render_episode(
    episode_folder,
    capture_interval=4,
    height=128,
    width=128,
    camera="agentview"
):

    episode_folder = Path(episode_folder)

    if capture_interval is None or capture_interval < 1:
        raise ValueError("Invalid capture interval")

    # Load episode data
    
    states = np.load(
        episode_folder / "observations/states.npy"
    )

    actions = np.load(
        episode_folder / "observations/actions.npy"
    )

    state_steps = np.load(
        episode_folder / "observations/state_steps.npy"
    )

    xml_path = episode_folder / "model.xml"

    metadata_path = episode_folder / "metadata.json"

    with metadata_path.open() as f:
        metadata = json.load(f)

    # Validate source data

    if not robotics_cpp.validate_action_state_alignment(
        states, actions
    ):
        raise ValueError("State-action alignment failed")

    if len(state_steps) != len(states):
        raise ValueError("State count mismatch")

    if not robotics_cpp.validate_steps(state_steps):
        raise ValueError("Invalid state timesteps")

    # Select camera timesteps

    camera_steps = np.arange(
        0,
        len(states),
        capture_interval,
        dtype=np.int64
    )

    images = np.empty(
        (len(camera_steps), height, width, 3),
        dtype=np.uint8
    )

    # Restore environment

    env = build_environment(has_renderer=False)

    try:

        load_source_model(env, xml_path)

        model = env.sim.model._model
        data = env.sim.data._data

        renderer = mujoco.Renderer(
            model,
            height=height,
            width=width
        )

        try:

            for i, step in enumerate(camera_steps):

                env.sim.set_state_from_flattened(
                    states[step]
                )

                env.sim.forward()

                renderer.update_scene(
                    data,
                    camera=camera
                )

                images[i] = renderer.render()

                if i % 50 == 0:
                    print(
                        f"Rendering: {i + 1}/{len(images)}"
                    )

        finally:
            renderer.close()

    finally:
        env.close()

    # Validate RGB alignment

    if not robotics_cpp.validate_camera_obs(
        states,
        images,
        camera_steps
    ):
        raise ValueError("Camera alignment failed")

    # Save RGB observations

    np.savez_compressed(
        episode_folder / "images.npz",
        images=images
    )

    np.save(
        episode_folder / "camera_steps.npy",
        camera_steps
    )

    # Update metadata

    metadata.update({

        "images_recorded": True,
        "num_images": len(images),

        "image_shape": list(images.shape[1:]),

        "camera": camera,

        "camera_capture_interval": capture_interval,

        "camera_frequency": (
            metadata["control_frequency"] /
            capture_interval
        ),

        "image_source": "simulation_state_replay",

        "dataset_status": "rgb_generated"
    })

    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=4)

    print("\nRGB reconstruction completed!")
    print("States:", states.shape)
    print("Actions:", actions.shape)
    print("Images:", images.shape)
    print("Camera steps:", camera_steps.shape)
    print("Camera frequency:", metadata["camera_frequency"])
    print("Dataset status:", metadata["dataset_status"])
