"""noramlization file crated seperately due to for both inference and train we need same normalization."""
import numpy as np

class StateNormalizer:
    def __init__(self,min_std_devi=1e-6):
        self.min_std_devi=min_std_devi
        self.mean=None
        self.std=None

    def fit(self,states):
        states=np.asarray(states,dtype=np.float32)

        if states.ndim!=2 or states.shape[1]!=25:
            raise ValueError("Expected states with shape (N, 25)")

        if len(states)==0:
            raise ValueError("States cannot be empty")

        if not np.all(np.isfinite(states)):
            raise ValueError("States contain invalid values")

        features =states[:,:21]
        self.mean=features.mean(axis=0)
        self.std=features.std(axis=0)

        self.std=np.maximum(self.std, self.min_std_devi)

    def transform(self,states):
        if self.mean is None or self.std is None:
            raise ValueError("Normalizer has not been fitted yet.")

        states=np.asarray(states,dtype=np.float32)

        if  states.ndim not in (1,2) or states.shape[-1]!=25:
            raise ValueError("Expected states with shape (N, 25) or (25,)")

        normalized_states=states.copy()
        normalized_states[...,:21]=(states[...,:21]-self.mean)/self.std

        return normalized_states

    def save(self, path):

        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted")

        np.savez_compressed(
            path,
            mean=self.mean,
            std=self.std,
            minimum_std=self.min_std_devi
        )

    def load(self,path):
        with np.load(path,allow_pickle=False) as data:
            mean=data["mean"].astype(np.float32)
            std=data["std"].astype(np.float32)
            minimum_std=data["minimum_std"].astype(np.float32)
        
        if mean.shape != (21,) or std.shape != (21,):
            raise ValueError("Invalid normalization dimensions")

        if not np.isfinite(mean).all():
            raise ValueError("Invalid mean values")

        if not np.isfinite(std).all():
            raise ValueError("Invalid std values")

        if not np.isfinite(minimum_std) or minimum_std <= 0:
            raise ValueError("Invalid minimum std")

        if np.any(std < minimum_std):
            raise ValueError("Std below minimum threshold")

        self.mean=mean
        self.std=std
        self.min_std_devi=minimum_std

    
 


