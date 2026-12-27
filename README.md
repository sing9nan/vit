# Vision Transformer from scratch on CIFAR-10

A winter 2026 project to deepen my understanding of the Vision Transformer architecture by building one from scratch in PyTorch.

**Result: 80.5% test accuracy** (mean of two seeds: 80.0% and 81.1%) with a 2.69M parameter model trained from scratch, without pretraining. The baseline without the learning rate schedule reaches 78.1%.

![Validation accuracy with and without augmentation](assets/aug_vs_noaug.png)

Random flips and crops raise validation accuracy by about 10 points, showing how much simple augmentation helps on a small dataset like CIFAR-10.

## Model

| Setting | Baseline |
|---|---|
| Input | 32×32 RGB |
| Patch size | 4 (64 patch tokens + 1 class token) |
| Embedding dim | 192 |
| Heads | 3 |
| Encoder blocks | 6, pre-norm |
| MLP ratio | 4, GELU |
| Position embedding | learned |
| Classifier | linear layer on the class token |

| File | Contents |
|---|---|
| `attention.py` | multi-head self-attention |
| `blocks.py` | transformer encoder block |
| `patch_embed.py` | patch embedding, class token, position embeddings |
| `vit.py` | full model |
| `data.py` | dataset and augmentation |
| `workflow.py` | training and evaluation |
| `test_modules.py` | unit tests |
| `sweep.bash`, `plot_results.py` | ablation runs, results table and plot |

## Usage

```bash
pip install -r requirements.txt

# Train the final model (CIFAR-10 downloads automatically)
python run.py train --augment --schedule cosine --seed 0 --output output/aug_cosine_seed0

# Train the ablation baseline (constant learning rate)
python run.py train --augment --seed 0 --output output/aug_seed0

# Evaluate on the test set (add --use_val for the validation set)
python run.py evaluate --model output/aug_cosine_seed0/checkpoint_best.pt --output output/aug_cosine_seed0

# Unit tests
python -m pytest -q test_modules.py

# All ablations (8 configs x 2 seeds), then the table and plot
bash sweep.bash
python plot_results.py
```

## Training setup

- 45,000 training and 5,000 validation images from a fixed split. The 10,000 test images are used only to report the baseline and the final model, not to choose settings.
- Images are normalized with the mean and std of the training images only.
- Augmentation: random horizontal flip, and random 32×32 crop after 4 pixels of zero padding.
- AdamW, learning rate 3e-4, weight decay 3e-4, batch size 100, 100 epochs, bf16 mixed precision.
- Learning rate schedule: constant for the baseline and all other ablations. The final model uses 1 epoch of linear warmup, then cosine decay to 1% of the peak.
- About 12 minutes per run at depth 6 on an RTX 4070 Ti SUPER.

## Ablations

Validation accuracy, averaged over the last 10 epochs and two seeds. Each row changes one thing from the baseline. Differences are computed before rounding.

| Config | Params | Val acc | Δ vs baseline | Seed gap |
|---|---|---|---|---|
| **Baseline** (depth 6, patch 4, learned pos, augmentation) | 2.69M | **77.9%** | | 0.6 |
| **Warmup + cosine schedule** (final model) | 2.69M | **80.4%** | +2.6 | 0.3 |
| 1D sin-cos position embedding | 2.68M | 77.6% | −0.3 | 2.2 |
| Transformer Depth 3 | 1.36M | 76.4% | −1.5 | 1.0 |
| Patch 8 | 2.71M | 73.5% | −4.4 | 0.3 |
| No position embedding | 2.68M | 69.8% | −8.1 | 0.7 |
| No augmentation | 2.69M | 68.2% | −9.7 | 0.4 |
| Transformer Depth 1 | 0.47M | 59.6% | −18.3 | 0.5 |

## Findings

- **Learning rate schedule:** Adding warmup and cosine decay raised accuracy by 2.6 points, and validation accuracy was much steadier over the last epochs. A likely reason is that the falling learning rate takes smaller steps as the model approaches a good solution, so it settles instead of overshooting.
- **Augmentation:** Random horizontal flips and random crops improved accuracy by almost 10 points. On a relatively small dataset like CIFAR-10 (45,000 training images), augmentation lets the model see more variety of the same objects, which helps it generalize.
- **Position embedding:** Removing the position embedding cost about 8 points. Attention has no built-in sense of patch order, so without it the model cannot tell where each patch came from. Learned and 1D sin-cos embeddings differed by only 0.3 points, which is smaller than the gap between seeds, so this experiment shows no clear difference between them. I kept the learned one for its flexibility.
- **Transformer Depth:** Accuracy rose from 59.6% with 1 block to 76.4% with 3 and 77.9% with 6. One block underfits: its training loss is still about 0.99 after 100 epochs, compared with 0.09 for 3 blocks. More depth gives the model more capacity, but most of the gain comes from the first 3 blocks.
- **Patch size:** Doubling the patch size from 4 to 8 leaves a quarter of the tokens (16 instead of 64) and cost 4.4 points. With fewer, larger patches, attention cannot compare the finer details of the image.

## Limitations and next steps

- **Overfitting:** The final model's training loss is close to zero (0.002), but validation accuracy stops near 80%. More regularization, such as dropout or stronger augmentation (for example, small rotations), might help.
- **Schedule:** Warmup and decay were tested together and only at a peak learning rate of 3e-4, so their separate effects and a higher peak are untested.
- **Seeds:** Each configuration was run with only two seeds, so small differences are not conclusive.

## Development log

Daily notes, including the bugs I hit, are in [LOG.md](LOG.md).
