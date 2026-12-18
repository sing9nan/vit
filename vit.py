import torch.nn as nn
from blocks import TransformerEncoderBlock
from patch_embed import PatchEmbedding

class ViT(nn.Module):
    def __init__(self, 
                 img_height:int,
                 img_width:int,
                 patch_size:int,
                 dim:int, 
                 head:int, 
                 layer:int, 
                 num_classes:int, 
                 mlp_ratio: int=4,
                 pos_embed: str="learned",
    ):
        super().__init__()
        self.embed = PatchEmbedding(img_height,img_width,patch_size,dim,pos_embed)
        self.encoder = nn.Sequential()
        for _ in range(layer): self.encoder.append(TransformerEncoderBlock(dim, head, mlp_ratio))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, img):
        x = self.embed(img)
        x = self.encoder(x)
        x = self.norm(x)
        return self.head(x[:, 0])  