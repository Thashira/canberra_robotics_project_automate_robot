"""this module will split episode responsible way"""


import numpy as np
from pathlib import Path
import json

class EpisodeSplitter:
    def __init__(self,train_ratio=0.8,validation_ratio=0.1,test_ratio=0.1,seed=42):
        self.ratios={"train":train_ratio,"validation":validation_ratio,"test":test_ratio}
        self.seed = seed
        self.splits = None

        self.validate_ratios()

    def validate_ratios(self):
        ratios=np.asarray(list(self.ratios.values()))

        if not np.isfinite(ratios).all():
            raise ValueError("Ratios must be finite numbers")
        
        if not np.isclose(ratios.sum(),1.0,atol=1e-8,rtol=0):
            raise ValueError("Ratios must sum to 1.0")

        if np.any(ratios<=0):
            raise ValueError("Ratios must be positive")
    """now we want to split total episodes so we have to split episodes in train,validation and test based on the ratios provided"""
    def allocate_counts(self,num_episodes):
        if num_episodes<len(self.ratios):
            raise ValueError("Number of episodes must be at least equal to the number of splits")

        ratios=np.asarray(list(self.ratios.values()))

        ideal=ratios*num_episodes

        counts=np.floor(ideal).astype(int)

        counts=np.maximum(counts,1)

        while counts.sum()>num_episodes:
            excess=counts-ideal
            excess[counts<=1]=-np.inf
            idx=np.argmax(excess)

            counts[idx]-=1
        while counts.sum()<num_episodes:
            deficit=ideal-counts
            idx=np.argmax(deficit)
            counts[idx]+=1

        return dict(zip(self.ratios.keys(),counts.tolist()))

    def split(self,episodes):
        episodes=sorted([Path(ep).name for ep in episodes if Path(ep).is_dir()])

        if len(episodes)!=len(set(episodes)):
            raise ValueError("Duplicate episode paths found")

        counts=self.allocate_counts(len(episodes))

        rng = np.random.default_rng(self.seed)
        rng.shuffle(episodes)
        splits={}
        start=0

        for name,count in counts.items():
            end=start+count
            splits[name]=episodes[start:start+count]
            start=end

        self.splits=splits
        self.validate_splits(episodes)
        return splits

    def validate_splits(self,episodes):
        if self.splits is None:
            raise ValueError("Splits have not been generated yet")

        if self.splits.keys()!=self.ratios.keys():
            raise ValueError("Split names do not match the specified ratios")

        expected={Path(ep).name for ep in episodes}

        assigned=[]

        for name,item in self.splits.items():
            if len(item)==0:
                raise ValueError(f"Split '{name}' is empty")
            assigned.extend(item)

        if len(assigned) != len(set(assigned)):
            raise ValueError("Duplicate episode assignments")

        actual=set(assigned)

        if actual != expected:
            missing=expected-actual
            unexpected=actual-expected

            raise ValueError(f"Missing: {missing}, Unexpected: {unexpected}")

        return True

    def save(self, path):

        if self.splits is None:
            raise RuntimeError("Splits have not been created")

        splits = {
            name: [Path(ep).name for ep in members]
            for name, members in self.splits.items()
        }

        data = {
            "version": 1,
            "seed": self.seed,
            "ratios": self.ratios,
            "num_episodes": sum(
                len(members) for members in splits.values()
            ),
            "splits": splits
        }

        path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    def load(self, path, episodes):

        with open(path, "r") as f:
            data = json.load(f)

        if data["version"] != 1:
            raise ValueError("Unsupported split file version")

        restored = EpisodeSplitter(
            train_ratio=data["ratios"]["train"],
            validation_ratio=data["ratios"]["validation"],
            test_ratio=data["ratios"]["test"],
            seed=data["seed"]
        )

        restored.splits = data["splits"]

        if data["num_episodes"] != len(episodes):
            raise ValueError("Episode count mismatch")

        restored.validate_splits(episodes)

        self.ratios = restored.ratios
        self.seed = restored.seed
        self.splits = restored.splits

        return self.splits





        
