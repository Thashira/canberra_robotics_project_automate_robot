import os 
import numpy as np
import time

from robosuite.wrappers import DataCollectionWrapper
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers import VisualizationWrapper
from robosuite.devices import Keyboard

from robosuite.scripts.collect_human_demonstrations import collect_human_trajectory
import json
import subprocess
import sys

from robotics.paths import PROCESSED_DEMONSTRATIONS, PROJECT_ROOT, RAW_DEMONSTRATIONS

#follwoing key is learning from LIBERO
OBSERVATION_KEYS = {
    "joint_positions": "robot0_joint_pos",
    "joint_velocities": "robot0_joint_vel",
    "gripper_positions": "robot0_gripper_qpos",
    "gripper_velocities": "robot0_gripper_qvel",
    "eef_positions": "robot0_eef_pos",
    "eef_orientations": "robot0_eef_quat",
    "object_positions": "Bread_pos",
    "object_orientations": "Bread_quat"
}

class DemonstrationCollectionWrapper(DataCollectionWrapper):

    def __init__(
        self,
        env,
        directory,
        collect_freq=1,
        flush_freq=100
    ):

        if collect_freq != 1:
            raise ValueError("collect_freq must be 1")

        super().__init__(
            env,
            directory,
            collect_freq=collect_freq,
            flush_freq=flush_freq
        )

        self.observations = {
            key: [] for key in OBSERVATION_KEYS
        }

        self.state_steps = []

        self._inside_step = False
        self._flush_pending = False

        self.episode_successful = False
        self.episode_num_actions = 0

    def _record_observation(self, obs):

        for name, key in OBSERVATION_KEYS.items():

            self.observations[name].append(
                np.asarray(obs[key]).copy()
            )

    def reset(self):

        super().reset()

        self.env.sim.forward()

        obs = self.env.unwrapped._get_observations(
            force_update=True
        )

        self.observations = {
            key: [] for key in OBSERVATION_KEYS
        }

        self.state_steps = [0]

        self.episode_successful = False
        self.episode_num_actions = 0

        self._flush_pending = False

        self._record_observation(obs)

        return obs

    def step(self, action):

        self._inside_step = True

        try:
            ret = super().step(action)

        finally:
            self._inside_step = False

        self.env.sim.forward()

        obs = self.env.unwrapped._get_observations(
            force_update=True
        )

        self._record_observation(obs)

        self.state_steps.append(self.t)

        self.episode_num_actions += 1

        if self.successful:
            self.episode_successful = True

        if self._flush_pending:
            self._flush()

        return obs, ret[1], ret[2], ret[3]

    def _flush(self):

        if self._inside_step:
            self._flush_pending = True
            return

        if not self.has_interaction or not self.states:
            return

        if len(self.states) != len(self.state_steps):
            raise ValueError("State timestep mismatch")

        for name, values in self.observations.items():

            if len(values) != len(self.states):
                raise ValueError(
                    f"Observation alignment failed: {name}"
                )

        t1, t2 = str(time.time()).split(".")

        state_path = os.path.join(
            self.ep_directory,
            f"state_{t1}_{t2}.npz"
        )

        observation_arrays = {
            name: np.asarray(values)
            for name, values in self.observations.items()
        }

        env_name = self.env.unwrapped.__class__.__name__

        np.savez_compressed(
            state_path,
            states=np.asarray(self.states),
            action_infos=self.action_infos,
            state_steps=np.asarray(
                self.state_steps,
                dtype=np.int64
            ),
            successful=self.successful,
            episode_successful=self.episode_successful,
            env=env_name,
            **observation_arrays
        )

        print(
            f"Saved chunk: {len(self.states)} states, "
            f"{len(self.action_infos)} actions"
        )

        self.states = []
        self.action_infos = []
        self.state_steps = []

        self.observations = {
            key: [] for key in OBSERVATION_KEYS
        }

        self.successful = False
        self._flush_pending = False

def create_environment():

    controller_config = load_composite_controller_config(
        controller=None,
        robot="Panda"
    )

    env = suite.make(
        env_name="PickPlaceBread",
        robots=["Panda"],
        controller_configs=controller_config,
        has_renderer=True,
        renderer="mjviewer",
        has_offscreen_renderer=False,
        render_camera="agentview",
        use_camera_obs=False,
        ignore_done=True,
        reward_shaping=True,
        control_freq=20
    )

    env = VisualizationWrapper(env)

    data_directory = str(RAW_DEMONSTRATIONS)

    os.makedirs(data_directory, exist_ok=True)

    env = DemonstrationCollectionWrapper(
        env,
        directory=data_directory,
        collect_freq=1,
        flush_freq=100
    )

    return env

def collect_one_episode():

    env = create_environment()

    device = Keyboard(
        env=env,
        pos_sensitivity=1.0,
        rot_sensitivity=1.0
    )

    print("\nStarting a new episode...")
    print("Complete the PickPlaceBread task.")

    # Collect human demonstration

    collect_human_trajectory(
        env=env,
        device=device,
        arm="right",
        max_fr=20,
        goal_update_mode="target"
    )

    if env.episode_num_actions == 0:
        print("No actions recorded.")
        return

    control_frequency = 20
    num_actions = env.episode_num_actions
    num_states = num_actions + 1

    # Episode metadata

    metadata = {
        "task": "PickPlaceBread",
        "robot": "Panda",
        "object": "Bread",

        "episode_successful": bool(
            env.episode_successful
        ),

        "num_actions": num_actions,
        "num_states": num_states,

        "control_frequency": control_frequency,
        "observation_frequency": control_frequency,

        "duration_seconds": (num_actions / control_frequency),

        "images_recorded": False,
        "num_images": 0,

        "observation_keys": OBSERVATION_KEYS,

        "source": "human_teleoperation",
        "dataset_status": "raw"
    }

    metadata_path = os.path.join(
        env.ep_directory,
        "episode_metadata.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nEpisode collection completed!")
    print("Task:", metadata["task"])
    print("Success:", metadata["episode_successful"])
    print("States:", num_states)
    print("Actions:", num_actions)
    print("Duration:", metadata["duration_seconds"])
    print("Images: Not recorded")
    print("Raw episode saved to:", env.ep_directory)

    return env.ep_directory