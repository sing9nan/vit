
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
- Layer norm over all channels in a token (1 stats per token), batch norm over one channel across batch (C stats, it also keep running stats), group norm over group of channels in a sample (G stats per sample).
- ViT use the class token to do prediction or no class token and mean over the tokens

## 2026-12-16
Finished: 
- Wrote unit test cases for all modules, all passed (test_modules.py)
- Data loader (split training to 45000(train), 5000(val)), cli parser, training loop with confusion matrix to select checkpoints
- Overfit train for 10 images (passed)

## 2026-12-17
Finished: 
- Image augmentation (crop, flip)
- 1D sincos positional embedding
- sweep training script
- Ablation comparison (layer, patch_size, pos_embed)

### Results (with fp32):
| Config | Params | Val acc | Δ vs baseline |
|---|---|---|---|
| Baseline (depth 6, patch 4, learned pos) | 2.69M | 78.2% | |
| Depth 3 | 1.36M | 76.1% | −2.2 |
| Depth 1 | 0.47M | 59.5% | −18.7 |
| Patch 8 | 2.71M | 73.2% | −5.0 |
| Pos embed: none | 2.68M | 69.7% | −8.5 |
| Pos embed: sincos 1D | 2.68M | 77.4% | −0.8  |

Setup: 100 epochs, batch 100, 45k/5k train/val split, constant lr 3e-4, fp32.
Noise: epoch-to-epoch val ±0.6-0.7%; seed gap ≤1% on baseline but 2.6% on sincos.
### Key takeaway
- Crop flip help the model. They show the same object at different positions and orientation.

## 2026-12-24
Finished: 
- Checkpoint config saving fix
- Evaluate function, evaluate on test or validation set
- Precision from fp16 to bf16, allows wider range with less floating point precision
- Replaced test script with pytest cases

### Key takeaway
- eval(): mode to eval mode, which stop all dropout and use the stored mean std for batch norm
- inference_mode(): inference only, output is not saved for the later part of the training(backward) 
- no_grad(): doesn't track gradient, but the output can be used in forward pass (ex. Frozen pretrain model)
- validation still use training mean, std to normalize dataset, because we cannot know the inference mean std
- buffer: not learnable parameters , parameter: learnable weights

### Bug encountered
- Checkpoint saving always save default model config, when the trained weight's config is changed, the evaluation load to default model and crash. 

## 2026-12-26
Finished: 
- All ablation run in bf16, plotting script
- README
- Move attention test to the test file
- cosine schedule

### Key takeaway
- LR schedule help improved the model performance.

