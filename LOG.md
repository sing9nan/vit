
## 2026-12-14
Finished: Multi Head Self Attention block (attention.py)
### Key takeaway for the day
- Split feature dimension to different head. Each head produce a NxN attention map. Allow one layer learn comparing different patterns between tokens. (Every qkv dimension will become dim//head) Final output concat all head back to full dimension.
- Each head uses dim//head features so that the final concat output matches input dimension and residual add works. Head allow layer to extract more attention patterns, but also reduced the representation of each information.
- Unpacked qkv are (3, B, H, N, D), with D = dim // head. The 3 is first so (q, k, v = packed) unpacks it. (N, D) is last so q @ k.T sums over D and gives an N×N token-to-token score matrix, with B and H as batch dimensions.

### Bugs encountered
- Packing as (3, B, N, H, D) made q @ k.T calculate similarity between heads instead of tokens. Need to use (3, B, H, N, D). 