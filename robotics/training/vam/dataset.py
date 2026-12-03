"""This will check from episodes what should selected for training and what should ignored. This will be used to create a dataset for training the VAM model."""

import torch
from torch.utils.data import Dataset

import json
from pathlib import Path
import numpy as np

from collections import OrderedDict


class VAMDataset(Dataset):
    def __init__(self, root, horizon=8,cache_size=8,normalizer=None,episode_name=None):
        self.root = Path(root)
        self.horizon = horizon
        self.episodes = []
        self.samples=[]
        self.cache_size = cache_size
        self.normalizer = normalizer

        if cache_size < 1:
            raise ValueError("Cache size must be positive")

        self.cache = OrderedDict()
        self.discover_episodes()
        if episode_name is not None:
            self.select_episode(episode_name)
        self.build_sample_index()

    def discover_episodes(self):
        episodes = sorted([ep for ep in self.root.glob("episode_*") if ep.is_dir()])

        for ep in episodes:
            metadata_path=ep/"metadata.json"
            if not metadata_path.exists():
                raise ValueError(f"Metadata file not found for episode: {ep}. Please ensure that the metadata.json file exists in each episode directory.")
            with open(metadata_path,"r") as f:
                metadata=json.load(f)

            if metadata.get("successful") is not True:
                print(f"Episode {ep.name} is unsuccessful.")
                continue

            if metadata.get("images_recorded") is not True:
                print(f"Episode {ep.name} has no RGB images.")
                continue

            if metadata.get("dataset_status") != "rgb_generated":
                print(f"Episode {ep.name} RGB generation pending.")
                continue
                
            self.episodes.append(ep)
    def build_sample_index(self):
        for ep in self.episodes:
            actions=ep/"observations"/"actions.npy"
            camera_steps=ep/"camera_steps.npy"
            actions = np.load(actions, mmap_mode="r")
            camera_steps = np.load(camera_steps, mmap_mode="r")
            num_actions=len(actions)
            for frame_idx,step in enumerate(camera_steps):
                step=int(step)
                if step+self.horizon<=num_actions:
                    self.samples.append((ep,frame_idx,step))

    def __len__(self):
        return len(self.samples)

    def load_episode(self,ep):
        obs=ep/"observations"

        with np.load(ep/"images.npz") as data:
            images=data["images"]
        actions=np.load(obs/"actions.npy",mmap_mode="r").astype(np.float32)

        state_fields = [
                            "joint_positions",
                            "joint_velocities",
                            "gripper_positions",
                            "gripper_velocities",
                            "eef_positions",
                            "eef_orientations"
                            ]

        states = np.concatenate(
                                [
                                    np.load(obs / f"{field}.npy")
                                    for field in state_fields
                                ],
                                axis=-1
                            ).astype(np.float32) 

        return {"images":images,"states":states,"actions":actions}  

    #following is to dela with cache
    def get_episode(self,ep):
        if ep in self.cache:
            self.cache.move_to_end(ep)
            return self.cache[ep]

        data =self.load_episode(ep)
        self.cache[ep]=data

        if len(self.cache)>self.cache_size:
            self.cache.popitem(last=False)
        return data

    def preprocess_image(self,image):
        image=torch.from_numpy(image).permute(2,0,1).float()/255.0
        return image.contiguous()

    def __getitem__(self,idx):
        ep,frame_idx,step=self.samples[idx]
        data = self.get_episode(ep)

        image= self.preprocess_image(data["images"][frame_idx])
        state=data["states"][step].copy()

        #normalizer object will injecct here
        if self.normalizer is not None:
            state = self.normalizer.transform(state)

        action=data["actions"][step:step+self.horizon].copy()
        return {"image":image,"state":torch.from_numpy(state),"actions":torch.from_numpy(action)} 

    def select_episode(self,episode_name):
        requested=[Path(ep).name for ep in episode_name ]

        if not requested:
            raise ValueError("No valid episode directories found in the provided list.")

        if len(episode_name)!=len(set(episode_name)):
            raise ValueError("Duplicate episode paths found")

        avalibale={ep.name: ep for ep in self.episodes}

        missing = set(requested) - set(avalibale)

        if missing:
            raise ValueError(f"Unavailable episodes: {missing}")

        self.episodes=[avalibale[name] for name in requested]
    
        


        
        
        
            
            