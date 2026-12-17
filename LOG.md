
## 2026-12-14
Finished: Multi Head Self Attention block (attention.py)
### Key takeaway for the day
- Split feature dimension to different head. Each head produce a NxN attention map. Allow one layer learn comparing different patterns between tokens. (Every qkv dimension will become dim//head) Final output concat all head back to full dimension.
- Each head uses dim//head features so that the final concat output matches input dimension and residual add works. Head allow layer to extract more attention patterns, but also reduced the representation of each information.
- Unpacked qkv are (3, B, H, N, D), with D = dim // head. The 3 is first so (q, k, v = packed) unpacks it. (N, D) is last so q @ k.T sums over D and gives an N×N token-to-token score matrix, with B and H as batch dimensions.

### Bugs encountered
- Packing as (3, B, N, H, D) made q @ k.T calculate similarity between heads instead of tokens. Need to use (3, B, H, N, D). 

## 2026-12-15
Finished: 
- Unit test Multi Head Self Attention block with the PyTorch built in scaled_dot_product_attention 
- Image patch tokenize and trainable position embedding (patch_embed.py)  
- Transformer encoder block
- ViT block

### Key takeaway
- Use Conv2d to extract patches and linear project to the desired feature dimension
- nn.Parameter make a tensor trainable.
- Way to init parameter (zeros, normal(Gaussian distribution)); rand[0,1) is not good, because all positive, mean is 0.5, that is too large.
- torch.repeat copies data (increase memory use), can use expand to replace
- Norm is learnable after normalization we have gamma and beta to shift and scale the data
- Layer norm over all channels in a sample (1 stats per sample), batch norm over one channel across batch (C stats, it also keep running stats), group norm over group of channels in a sample (G stats per sample).
- ViT use the class token to do prediction or no class token and mean over the tokens

## 2026-12-16
Finished: 
- Wrote unit test cases for all modules, all passed (test_attention.py)
- Data loader (split training to 45000(train), 5000(val)), cli parser, training loop with confusion to select checkpoints
- Overfit train for 10 images (passed)

## 2026-12-17
Finished: 
- Image augmentation (crop, flip, noise)

### Key takeaway
- Crop flip help the model. They show the same object at different positions and orientation.