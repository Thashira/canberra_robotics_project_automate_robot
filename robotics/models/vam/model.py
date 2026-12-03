import torch
from torch import nn

from .vision_encoder import VisionEncoder
from .state_encoder import StateEncoder
from .fusion import Fusion
from .action_head import ActionHead

class VAM(nn.Module):
    def __init__(self):
        super().__init__()

        self.vision_encoder =   VisionEncoder()
        self.state_encoder  =   StateEncoder()
        self.fusion         =   Fusion(self.vision_encoder.output_dim,self.state_encoder.output_dim)

        self.action_head = ActionHead(self.fusion.output_dim)

    def forward(self,images,states):
        vision_features = self.vision_encoder(images)
        state_features  = self.state_encoder(states)


        fused_features= self.fusion(vision_features,state_features)
        motion,gripper =self.action_head(fused_features)


        return motion,gripper
    
    @torch.no_grad
    def PredictActions(self,images,states):
        motion,gripper_logits=self.forward(images,states)
        #without sigmoid direct calculation i.e. when we have sig(z)>=0.5 is 1 else -1 by maths 0.5=1/(1+e^(z)) => z>=0.5
        gripper=torch.where(gripper_logits>=0,1,-1).to(motion.dtype) 

        return torch.cat([motion,gripper],dim=-1)
    




    


