import torch

def test_attention(dim, head ):
    from attention import MultiHeadSelfAttention
    atten = MultiHeadSelfAttention(dim, head)
    input1 = torch.rand((1,8,dim), dtype=torch.float32)
    assert atten(input1).shape == input1.shape

test_attention(192,4)
test_attention(192,3)

for head in (1, 3, 4, 6):
    from attention import MultiHeadSelfAttention
    m = MultiHeadSelfAttention(192, head)
    m.test(torch.randn(2, 16, 192))

def test_patch(B, input_w, patch_size, dim):
    from patch_embed import PatchEmbedding
    patch_extracter = PatchEmbedding(input_w,input_w,patch_size,dim)
    input1 = torch.rand((B,input_w,input_w,3), dtype=torch.float32)
    return patch_extracter(input1) 

assert list(test_patch(1, 32, 4, 192).shape) == [1, (32**2//4**2)+1, 192] # B, N, D
assert list(test_patch(10, 32, 4, 192).shape) == [10, (32**2//4**2)+1, 192] # B, N, D
assert list(test_patch(1, 32, 8, 192).shape) == [1, (32**2//8**2)+1, 192] # B, N, D

try:
    test_patch(32, 32, 5, 192)
except AssertionError:
    pass                      
else:
    raise RuntimeError("patch_size=5 should have raised")
    


def test_block(dim, head):
    from blocks import TransformerEncoderBlock
    block = TransformerEncoderBlock(dim, head)
    input1 = torch.rand((10,8,dim), dtype=torch.float32)
    assert input1.shape == block(input1).shape

    input2 = torch.rand((1,1,dim), dtype=torch.float32)
    assert input2.shape == block(input2).shape

    return 

test_block(192, 4)


def test_vit(input_w, patch_size, dim, head, layer, num_classes):
    from vit import ViT
    model = ViT(input_w, input_w, patch_size, dim, head,layer, num_classes)

    input1 = torch.rand((1,input_w,input_w,3), dtype=torch.float32)
    assert list(model(input1).shape) == [1,num_classes]

    input2 = torch.rand((10,input_w,input_w,3), dtype=torch.float32)
    assert list(model(input2).shape) == [10,num_classes]

def test_vit_grad():
    import torch.nn.functional as F
    from vit import ViT
    model = ViT(32,32,4,192,4,1,10)
    input1 = torch.rand((4,32,32,3), dtype=torch.float32)
    y = torch.randint(0, 10, (4,))  
    logits1 = model(input1)
    loss = F.cross_entropy(logits1, y)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} have no gradient"

test_vit(32, 8, 192, 4, 1, 10)
test_vit(32, 8, 192, 1, 1, 10)
test_vit(32, 8, 192, 6, 1, 10)

test_vit_grad()
