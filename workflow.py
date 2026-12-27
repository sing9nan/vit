
from torch.utils.data import DataLoader
from torchvision import datasets
import torch.nn.functional as F

import copy
from data import CIFARDataSet
from helper import write_json
import random
import numpy as np
import torch
from tqdm import tqdm
import time

from pathlib import Path
import math
MODEL_CONFIG = {
    "ViT_model": {
        "name": "ViT",
        "image_width": 32,
        "image_height": 32,
        "patch": 4,
        "dim": 192,
        "head": 3,
        "layer": 6,
        "num_classes": 10,
        "mlp_ratio": 4,
        "pos": "learned",
    }
}

def atomic_save(value, path):
    """Replace a complete checkpoint only after torch.save succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)

def device_name(name):
    """Select CUDA when available, while retaining CPU smoke-test support."""
    return (
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else ("cpu" if name == "auto" else name)
    )

def train(args):
    from vit import ViT
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = device_name(args.device)
    use_amp = device == "cuda"

    ds = datasets.CIFAR10("data", train=True, download=True)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(50000, generator=g).tolist()
    train_idx, val_idx = perm[:45000], perm[45000:]
    if(args.overfit):
        train_idx, val_idx = perm[:10], perm[:10]
    ds.targets = np.array(ds.targets)

    mean = (np.mean(ds.data[train_idx], axis=(0,1,2)) / 255.0).astype(np.float32)
    std = (np.std(ds.data[train_idx], axis=(0,1,2)) / 255.0).astype(np.float32)
    
    train_data = CIFARDataSet(ds.data[train_idx], ds.targets[train_idx], mean, std, args.augment)
    val_data = CIFARDataSet(ds.data[val_idx], ds.targets[val_idx], mean, std, False)
    loader = DataLoader(
        train_data,
        batch_size= 2 if args.overfit else args.batch_size,
        num_workers=args.workers,
        shuffle=True,
        pin_memory=use_amp,
    )
    validation = DataLoader(
        val_data,
        batch_size= 2 if args.overfit else args.batch_size,
        num_workers=args.workers,
        pin_memory=use_amp,
    )

    cfg = copy.deepcopy(MODEL_CONFIG["ViT_model"])
    cfg.update(
        patch=args.patch,
        dim=args.dim,
        head=args.head,
        layer=args.layer,
        mlp_ratio=args.mlp_ratio,
        pos=args.pos, 
    )
    assert cfg["dim"] % cfg["head"] == 0, "dim must be divisible by head"
    assert cfg["image_height"] % cfg["patch"] == 0, "patch must divide the image size"

    model = ViT(cfg["image_height"], cfg["image_width"], cfg["patch"], cfg["dim"],
                cfg["head"], cfg["layer"], cfg["num_classes"], cfg["mlp_ratio"], cfg["pos"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    epochs = 1 if args.smoke else max(args.epochs, 1)

    scheduler = None
    if args.schedule == "cosine":
        total, warm = epochs * len(loader), len(loader)
        def lr_scale(step):
            if step < warm:
                return (step + 1) / warm
            t = (step - warm) / max(1, total - warm)
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    history = []
    best = -1.0
    best_checkpoint = None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        epoch_start = time.perf_counter()
        bar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False, dynamic_ncols=True)
        for batch_index, batch in enumerate(bar, 1):
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                optimizer.zero_grad(set_to_none=True)
                img = batch["image"].to(device)
                label = batch["label"].to(device)
                logits = model(img)
                loss = F.cross_entropy(logits, label)
                loss.backward()
                optimizer.step()
                if args.schedule == "cosine":
                    scheduler.step()
                losses.append(float(loss.detach()))
            bar.set_postfix(loss=f"{np.mean(losses):.4f}") 

        model.eval()
        confusions = torch.zeros((10, 10), dtype=torch.long)
        with torch.inference_mode():
            for batch in validation:
                with torch.autocast(
                    device_type=device, dtype=torch.bfloat16, enabled=use_amp
                ):
                    img = batch["image"].to(device)
                    label = batch["label"].to(device)
                    pred = model(img).argmax(dim=-1)
                    idx = label * 10 + pred 
                    confusions += torch.bincount(idx, minlength=10**2).reshape(10, 10).cpu()

            class_recall = torch.diag(confusions) / torch.clamp((torch.sum(confusions,dim=1)),min=1)
            class_precision = torch.diag(confusions) /  torch.clamp(torch.sum(confusions,dim=0), min=1) 
            mean_recall = torch.mean(class_recall)
            mean_precision = torch.mean(class_precision)
            accuracy = torch.diag(confusions).sum() / confusions.sum()
            metrics ={"Accuracy" : float(accuracy.numpy()),
                      "Mean Recall": float(mean_recall.numpy()),
                      "Mean precision": float(mean_precision.numpy()),
                      "Class recall": class_recall.numpy().tolist(),
                      "Class precision": class_precision.numpy().tolist()}
            row = dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                lr=optimizer.param_groups[0]["lr"],
                validation=metrics,
                seconds=time.perf_counter() - epoch_start,
            )
            history.append(row)
            if(args.smoke):
                write_json(args.output / "smoke_training_curve.json", history)
            else:
                write_json(args.output / "training_curve.json", history)

        # Checkpoints
        ckpt = dict(
            model_state=model.state_dict(),
            epoch=epoch,
            validation=metrics,
            config = cfg,
        )

        if accuracy > best:
            best = accuracy
            best_checkpoint = copy.deepcopy(ckpt)
            best_checkpoint["model_state"] = {
                k: v.detach().cpu().clone() for k, v in ckpt["model_state"].items()
            } 
            best_path = (
                args.output / "smoke_checkpoint_best.pt"
                if args.smoke
                else  args.output / "checkpoint_best.pt"
            )
            atomic_save(best_checkpoint, best_path)

        recovery = dict(
            **ckpt,
            resume_format=1,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict() if scheduler else None,
            history=history,
            best=best,
            best_checkpoint=best_checkpoint,
        )
        atomic_save(recovery, args.output / "checkpoint_last.pt")

def evaluate(args):
    from vit import ViT
    device = device_name(args.device)
    use_amp = device == "cuda"

    ds = datasets.CIFAR10("data", train=True, download=True)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(50000, generator=g).tolist()
    training_idx, val_idx = perm[:45000], perm[45000:]
    mean = (np.mean(ds.data[training_idx], axis=(0,1,2)) / 255.0).astype(np.float32)
    std = (np.std(ds.data[training_idx], axis=(0,1,2)) / 255.0).astype(np.float32)

    if args.use_val:
        ds.targets = np.array(ds.targets)
        data = CIFARDataSet(ds.data[val_idx], ds.targets[val_idx], mean, std, False)

    else:
        ds = datasets.CIFAR10("data", train=False, download=True)
        ds.targets = np.array(ds.targets)
        data = CIFARDataSet(ds.data, ds.targets, mean, std, False)

    loader = DataLoader(
        data,
        batch_size= 2 if args.overfit else args.batch_size,
        num_workers=args.workers,
        pin_memory=use_amp,
    )

    checkpoint = torch.load(args.model, map_location=device, weights_only=True)

    cfg = checkpoint["config"]
    model = ViT(cfg["image_height"], cfg["image_width"], cfg["patch"], cfg["dim"],
                cfg["head"], cfg["layer"], cfg["num_classes"], cfg["mlp_ratio"], cfg["pos"]).to(device)
    model.load_state_dict(checkpoint["model_state"])

    model.eval()
    confusions = torch.zeros((10,10),dtype=torch.int32)
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                img = batch["image"].to(device)
                label = batch["label"].to(device)
                pred = model(img).argmax(dim=-1)
                idx = label * 10 + pred 
                confusions += torch.bincount(idx, minlength=10**2).reshape(10, 10).cpu()

        class_recall = torch.diag(confusions) / torch.clamp((torch.sum(confusions,dim=1)),min=1)
        class_precision = torch.diag(confusions) /  torch.clamp(torch.sum(confusions,dim=0), min=1) 
        mean_recall = torch.mean(class_recall)
        mean_precision = torch.mean(class_precision)
        accuracy = torch.diag(confusions).sum() / confusions.sum()
        metrics = {"Accuracy" : float(accuracy.numpy()),
                    "Mean Recall": float(mean_recall.numpy()),
                    "Mean precision": float(mean_precision.numpy()),
                    "Class recall": class_recall.numpy().tolist(),
                    "Class precision": class_precision.numpy().tolist()}
        row = dict(model=args.model,
                   results=metrics,
                   config=cfg)
        write_json(args.output / "evaluate.json", row)

