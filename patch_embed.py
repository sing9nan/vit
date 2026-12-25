import torch.nn as nn
import torch

class PatchEmbedding(nn.Module):
    def __init__(self, img_height:int, img_width:int, patch_size:int, feat_dim:int, pos_embed:str):
        super().__init__()
        assert img_height % patch_size == 0 and img_width % patch_size == 0, f"{img_height}x{img_width} not divisible by patch {patch_size}"

        self.width = img_width
        self.height = img_height
        self.patch_size = patch_size
        self.N = (img_width * img_height) // (patch_size)**2
        self.dim = feat_dim

        self.extract_patch_proj = nn.Conv2d(3, self.dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.class_token = nn.Parameter(torch.zeros((1,1,self.dim)))
        if(pos_embed == "learned"):
            self.pos_emb = nn.Parameter(torch.zeros(1,self.N+1,self.dim))
            nn.init.trunc_normal_(self.pos_emb, std=0.02) # Start with small number
        elif(pos_embed == "sincos"):
            pos = torch.arange(self.N+1).unsqueeze(-1)
            i = torch.arange(self.dim//2)
            odd = torch.sin(pos/(10000)**(2*i/self.dim))
            even = torch.cos(pos/(10000)**(2*i/self.dim)) 

            table = torch.zeros(1, self.N+1, self.dim)
            table[:, :, 1::2] = odd
            table[:, :, 0::2] = even
            table[:, 0] = 0
            self.register_buffer("pos_emb", table)
        else:
            self.register_buffer("pos_emb", torch.zeros(1, self.N+1, self.dim))
        

    def forward(self, img):
        # img shape: B, H, W, C
        B, H, W, C = img.shape
        img = img.permute(0,3,1,2)

        z = torch.flatten(self.extract_patch_proj(img),2,3).transpose(1,2) # Flatten and perform trainable linear projection
        z = torch.concat((self.class_token.expand(B,-1,-1), z),dim=1)
        z = z + self.pos_emb 

        return z 