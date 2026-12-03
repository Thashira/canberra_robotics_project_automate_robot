from torch import nn

class StateEncoder(nn.Module):
    def __init__(self,input_dim=25,output_dim=128):
        super().__init__()
        self.input_dim=input_dim
        self.output_dim=output_dim

        self.network = nn.Sequential(nn.Linear(self.input_dim,64),nn.ReLU(),nn.Linear(64,output_dim),nn.ReLU())
    def forward(self,states):
        return self.network(states)

