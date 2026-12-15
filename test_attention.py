import torch, torch.nn.functional as F
from attention import MultiHeadSelfAttention
from blocks import TransformerEncoderBlock
from vit import ViT
import torch

model = MultiHeadSelfAttention(10,5)

input = torch.rand((2,16,10),dtype=torch.float32)
model(input)


from patch_embed import PatchEmbedding

p = PatchEmbedding(64,64,8,8)

ins = torch.rand((3,64,64,3), dtype=torch.float32)
in1 = p(ins)

model = TransformerEncoderBlock(8,4)
model(in1)

model = ViT(64,64,8,8,4,1,10,4)
x = model(ins)
print(x.shape)