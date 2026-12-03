import torch
from torch import nn

class ActionHead(nn.Module):
    def __init__(self,input_dim=256,action_dim=7,horizon=8):
        super().__init__()
        self.input_dim=input_dim
        self.action_dim=action_dim
        self.horizon=horizon
        self.motion_dim=action_dim-1

        self.motion_head = nn.Sequential(nn.Linear(input_dim,self.motion_dim*horizon),nn.Tanh())
        self.gripper_head = nn.Sequential(nn.Linear(input_dim,horizon))


    def forward(self,feature):
        batch_size=feature.shape[0]
        motion=self.motion_head(feature).reshape(batch_size,self.horizon,self.motion_dim)
        gripper_logits=self.gripper_head(feature).reshape(batch_size,self.horizon,1)

        return motion,gripper_logits
        


