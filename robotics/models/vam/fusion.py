import torch
from torch import nn
import torch.nn.functional as F

class Fusion(nn.Module):
    def __init__(self,vision_dim=512,state_dim=128,output_dim=256,normalized="scaled_l2",alpha=8.0):
        super().__init__()
        self.vision_dim=vision_dim
        self.state_dim=state_dim
        self.output_dim=output_dim
        self.normalized=normalized
        self.alpha=alpha

        if normalized not in ("none","scaled_l2","layer_norm"):
            raise ValueError(f"Invalid normalized value: {normalized}. Must be one of 'none', 'scaled_l2', or 'layer_norm'.")

        if alpha <0 :#this is not learingn rate its L2 norm scaler
            raise ValueError(f"Invalid alpha value: {alpha}. Must be between 0 and 1.")
        

        self.network = nn.Sequential(nn.Linear(vision_dim+state_dim,output_dim),nn.ReLU())

    def normalize(self,features):
        if self.normalized=="scaled_l2":
            return F.normalize(features.float(),p=2,dim=-1,eps=1e-12).to(features.dtype)*self.alpha
        elif self.normalized=="layers_norm":
            return F.layer_norm(features,(features.shape[-1],))
        else:
            return features

    def forward(self,vision_features,state_features):
        vision_features=self.normalize(vision_features)
        state_features=self.normalize(state_features)
        combined_features=torch.cat([vision_features,state_features],dim=-1)
        return self.network(combined_features)

