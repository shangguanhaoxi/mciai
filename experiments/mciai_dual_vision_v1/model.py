import torch
from torch import nn

class SpatialPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(128,64), nn.Tanh(), nn.Linear(64,1))
    def forward(self, x):
        return (x * self.score(x).softmax(dim=1)).sum(dim=1)

class DualVisionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152,128), nn.GELU())
        self.bmode_pool = SpatialPool()
        self.cdfi_pool = SpatialPool()
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Dropout(.2), nn.Linear(256,5))
    def forward(self, tokens):
        if tokens.ndim != 4 or tokens.shape[1:] != (2,256,1152):
            raise ValueError(f"Invalid token shape: {tokens.shape}")
        z = self.projection(tokens.float())
        return self.classifier(torch.cat((self.bmode_pool(z[:,0]), self.cdfi_pool(z[:,1])),dim=-1))
