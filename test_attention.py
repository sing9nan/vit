import torch, torch.nn.functional as F
from attention import MultiHeadSelfAttention
import torch

model = MultiHeadSelfAttention(10,5)

input = torch.rand((2,16,10),dtype=torch.float32)
model(input)


from patch_embed import PatchEmbedding

p = PatchEmbedding(64,64,8,8)

ins = torch.rand((3,64,64,3), dtype=torch.float32)
p(ins)