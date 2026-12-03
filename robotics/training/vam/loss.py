import torch
from torch import nn
import torch.nn.functional as F

class VAMLoss(nn.Module):
    def __init__(self,gripper_weight=1.0,active_motion_weight=1.0,active_threshold=0.05):
        super().__init__()
        self.gripper_weight=gripper_weight
        self.active_motion_weight=active_motion_weight
        self.active_threshold=active_threshold
        self.motion_loss = nn.MSELoss()
        self.gripper_loss = nn.BCEWithLogitsLoss()

    def forward(self,motion,logit,targets):
        motion_targets= targets[...,:-1]
        gripper_target=targets[...,-1:]

        gripper_target=(gripper_target+1)/2

        squared_error=(motion-motion_targets)**2
        weights=torch.ones_like(motion_targets)
        active_mask=(motion_targets.abs()>self.active_threshold)
        weights[active_mask]=self.active_motion_weight

        motion_error=(weights*squared_error).sum()/weights.sum()

        gripper_error=F.binary_cross_entropy_with_logits(logit,gripper_target)

        total_loss=(motion_error+self.gripper_weight*gripper_error)

        return total_loss,motion_error ,gripper_error







