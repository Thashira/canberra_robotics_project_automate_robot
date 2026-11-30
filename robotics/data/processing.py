import json
import shutil
from pathlib import Path
import numpy as np
import robotics_cpp
import os

OBSERVATION_NAMES=(
    "joint_positions",
    "joint_velocities",
    "gripper_positions",
    "gripper_velocities",
    "eef_positions",
    "eef_orientations",
    "object_positions",
    "object_orientations"
)

def process_episode(raw_folder,output_folder):
    raw_folder=Path(raw_folder)
    output_folder=Path(output_folder)

    files=sorted(list(raw_folder.glob("state_*.npz")))

    if not files:
        raise ValueError(f"No state files found at {raw_folder}")

    chunks=[]

    for file in files:

        with np.load(file,allow_pickle=True) as data:
            chunks.append((int(data["state_steps"][0]),file))

    chunks.sort(key=lambda x:x[0])

    state_chuncks=[]
    action_chunks=[]
    step_chunks  =[]

    observed_chunks={
        name: [] for name in OBSERVATION_NAMES
    }

    successful=False

    #load raw chunks 
    for _ , file in chunks:
        with np.load(file,allow_pickle=True) as data:
            state_chuncks.append(data["states"])
            action_chunks.append(data["action_infos"])
            step_chunks.append(data["state_steps"])

            for name in OBSERVATION_NAMES:
                observed_chunks[name].append(data[name])

            successful =successful or bool(data["episode_successful"])

    #cpp aggregation

    states=robotics_cpp.aggregate_states(state_chuncks)

    actions=robotics_cpp.extract_actions(action_chunks)

    steps=np.concatenate(step_chunks)

    observations= {name:np.concatenate(values,axis=0) for name,values in observed_chunks.items()}

    #validate

    if not robotics_cpp.validate_action_state_alignment(states, actions):
        raise ValueError("State-action alignment failed")

    if len(steps) != len(states):
        raise ValueError("State timestep count mismatch")

    if not robotics_cpp.validate_steps(steps):
        raise ValueError("Invalid state timesteps")

    for name,values in observations.items():
        if len(values) != len(states):
            raise ValueError(f"Observation alignment failed: {name}")

    
    arrays = {"states":states,"actions":actions,**observations}

    for name,values in arrays.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values found in {name}")

    #load original metadata

    metadata_path = raw_folder / "episode_metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with metadata_path.open() as f:
        metadata=json.load(f)

    if metadata["num_actions"] != len(actions):
        raise ValueError("Meatdata action count mismatch")

    if bool(metadata["episode_successful"]) != successful: 
        raise ValueError("Metadata success mismatch")

    xml_path=os.path.join(raw_folder,"model.xml")

    #save processed data

    output_folder.mkdir(parents=True, exist_ok=True)
    obs_folder = output_folder / "observations"
    obs_folder.mkdir(exist_ok=True)



    np.save(os.path.join(obs_folder,"states.npy"),states)
    np.save(os.path.join(obs_folder,"actions.npy"),actions)
    np.save(os.path.join(obs_folder,"state_steps.npy"),steps)

    for name,values in observations.items():
        np.save(os.path.join(obs_folder,f"{name}.npy"),values)

    shutil.copy2(xml_path,os.path.join(output_folder,"model.xml"))

    metadata.update({"episode":output_folder.name,
                        "raw_episode":raw_folder.name,
                        "num_of_chunks":len(chunks),
                        "num_states":len(states),
                        "num_actions":len(actions),
                        "state_dimentions":states.shape[1],
                        "actions_dimention":actions.shape[1],
                        "observed_dimentions":{name: list(values.shape[1:]) for name,values in observations.items()},
                        "duration_second":(len(actions)/metadata["control_frequency"]),
                        "successful":successful,
                        "images_recorded":False,
                        "num_images":0,
                        "processing_background":"cpp/Numpy",
                        "dataset_status":"waiting for images"})

    with (output_folder / "metadata.json").open("w") as f:
        json.dump(metadata,f,indent=4)

    print("\nDataset processing completed!")
    print("States:", states.shape)
    print("Actions:", actions.shape)
    print("Observations:", len(observations))
    print("Success:", successful)
    print("Duration:", metadata["duration_seconds"])
    print("Dataset status:", metadata["dataset_status"])
    print("Output:", output_folder)
        
        

