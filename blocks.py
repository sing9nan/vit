import torch.nn.functional as F
import torch.nn as nn
import torch
from attention import MultiHeadSelfAttention

class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim:int, head: int, mlp_ratio: int=4):
        super().__init__()
        self.attent = MultiHeadSelfAttention(dim, head)
        self.norm1 = nn.LayerNorm([dim])
        self.mlp = nn.Sequential(nn.Linear(dim, dim*mlp_ratio),
                                nn.GELU(),
                                nn.Linear(dim*mlp_ratio, dim),
                                )
        self.norm2 = nn.LayerNorm([dim])

    def forward(self, x):
        h1 = self.attent(self.norm1(x))+x
        h2 = self.mlp(self.norm2(h1))+h1
        return h2 