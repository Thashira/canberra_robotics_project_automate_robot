import time
import numpy as np
import mujoco.viewer
from pathlib import Path

from robotics.simulations.environment import (
    build_environment,
    load_source_model
)

episode = Path("datasets/processed/demonstrations/episode_006")
states = np.load(episode / "observations/states.npy")

# Disable robosuite's old viewer and use MuJoCo's native passive viewer directly
env = build_environment(has_renderer=False)

try:
    load_source_model(env, episode / "model.xml")

    print("Total states:", len(states))
    print("Starting replay...")

    # Launch passive viewer bound to the loaded model & data
    with mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data) as viewer:
        for state in states:
            if not viewer.is_running():
                break
            start = time.perf_counter()

            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            viewer.sync()  # Updates the visible window

            elapsed = time.perf_counter() - start
            time.sleep(max(0, 1/20 - elapsed))

    print("Replay completed!")

finally:
    env.close()
