from attention import MultiHeadSelfAttention
import torch

model = MultiHeadSelfAttention(8,4)

x = torch.tensor(((1,0,0,0,1,0,0,0),(0,1,0,0,1,0,0,0),(0,0,1,0,1,0,0,0),(0,0,1,0,1,0,0,0)),dtype=torch.float32)
x = x.unsqueeze(0)
print(x.shape)
model(x)