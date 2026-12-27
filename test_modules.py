import torch
import pytest

@pytest.mark.parametrize("dim, head",[(192,4),(192,3)])
def test_attention_output_shape(dim, head ):
    from attention import MultiHeadSelfAttention
    atten = MultiHeadSelfAttention(dim, head)
    input1 = torch.rand((1,8,dim), dtype=torch.float32)
    assert atten(input1).shape == input1.shape

@pytest.mark.parametrize("head",[1,2,3,4,6])
def test_attention_matches_pytorch(head):
    import torch.nn.functional as F
    from attention import MultiHeadSelfAttention
    B, N, dim = 2, 16, 192
    m = MultiHeadSelfAttention(dim, head)
    x = torch.randn(B, N, dim)

    packed = m.qkv(x).reshape(B, N, 3, head, dim // head).permute(2, 0, 3, 1, 4)
    q, k, v = packed
    ref = F.scaled_dot_product_attention(q, k, v)
    ref = m.proj(ref.transpose(1, 2).reshape(B, N, dim))

    assert torch.allclose(m(x), ref, atol=1e-5)

@pytest.mark.parametrize("B, input_w, patch_size, dim",[(1,32,4,192),(3,32,8,192)])
def test_patch(B, input_w, patch_size, dim):
    from patch_embed import PatchEmbedding
    patch_extracter = PatchEmbedding(input_w,input_w,patch_size,dim,"learned")
    input1 = torch.rand((B,input_w,input_w,3), dtype=torch.float32)
    assert list(patch_extracter(input1).shape) == [B, (input_w**2//patch_size**2)+1, dim] 

@pytest.mark.parametrize("B, input_w, patch_size, dim",[(1,32,5,192),(3,30,4,192)])
def test_patch_wrong_patch_size(B, input_w, patch_size, dim):
   with pytest.raises(AssertionError):
        from patch_embed import PatchEmbedding
        PatchEmbedding(input_w,input_w,patch_size,dim,"learned")
        
@pytest.mark.parametrize("dim, head",[(192,4),(192,3)])
def test_block_output_shape(dim, head):
    from blocks import TransformerEncoderBlock
    block = TransformerEncoderBlock(dim, head)
    input1 = torch.rand((10,8,dim), dtype=torch.float32)
    assert input1.shape == block(input1).shape

    input2 = torch.rand((1,1,dim), dtype=torch.float32)
    assert input2.shape == block(input2).shape

@pytest.mark.parametrize("input_w, patch_size, dim, head, layer, num_classes",[(32, 8, 192, 4, 1, 10),
                                                                               (32, 8, 192, 1, 1, 10),
                                                                               (32, 8, 192, 6, 1, 10)])
def test_vit_output_shape(input_w, patch_size, dim, head, layer, num_classes):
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

@pytest.mark.parametrize("mode",["none","learned","sincos"])
def test_embedding(mode):
    from patch_embed import PatchEmbedding
    if(mode == "none"):
        p = PatchEmbedding(32,32,4,192,"none")
        assert (torch.all(p.state_dict()["pos_emb"] == 0))
    elif(mode == "learned"):
        p = PatchEmbedding(32,32,4,192,"learned") 
        assert "pos_emb" in p.state_dict() and "pos_emb" in dict(p.named_parameters())
    elif(mode == "sincos"):
        p = PatchEmbedding(32,32,4,192,"sincos") 
        assert "pos_emb" in p.state_dict() and "pos_emb" not in dict(p.named_parameters())