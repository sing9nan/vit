import torch
import torch.nn as nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim:int, head: int):
        super().__init__()
        self.d = dim // head
        self.head = head
        self.qkv = nn.Linear(dim, 3*dim)
        self.proj = nn.Linear(dim, dim)


    def forward(self, x: torch.Tensor):
        B, N, C = x.shape

        packed = self.qkv(x)
        packed = packed.reshape(B, N, 3, self.head, self.d)
        packed = packed.permute(2, 0, 3, 1 ,4)

        q, k, v = packed
        dot = q @ k.transpose(2,3)
        A = torch.softmax(dot / torch.sqrt(torch.tensor(self.d)), dim=-1)

        sum = A@v
        sum = sum.transpose(1,2).reshape(B,N,C)
        return self.proj(sum) 

    def test(self, x: torch.Tensor):
        import torch.nn.functional as F
        B, N, C = x.shape

        packed = self.qkv(x)
        packed = packed.reshape(B, N, 3, self.head, self.d)
        packed = packed.permute(2, 0, 3, 1 ,4)

        q, k, v = packed
        dot = q @ k.transpose(2,3)
        A = torch.softmax(dot / torch.sqrt(torch.tensor(self.d)), dim=-1)
        mine = A @ v
        ref = F.scaled_dot_product_attention(q, k, v)
        print((mine - ref).abs().max())
        assert torch.allclose(mine, ref, atol=1e-5)