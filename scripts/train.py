import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
from typing import Dict, List, Optional, Tuple
from scripts.models import DeepDilatedCNN, ShallowCNN, build_model, count_parameters

def pearson_r_batch(pred: torch.Tensor, target: torch.Tensor) -> float:

    pred_np   = pred.detach().cpu().numpy().reshape(-1)
    target_np = target.detach().cpu().numpy().reshape(-1)
    r, _      = pearsonr(pred_np, target_np)
    return float(r)

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """
    Run one training epoch.

    Returns:
        dict with keys 'loss' and 'pearson_r'
    """
    model.train()
    total_loss, total_r, n_batches = 0.0, 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        total_r    += pearson_r_batch(pred, y)
        n_batches  += 1

    return {"loss": total_loss / n_batches, "pearson_r": total_r / n_batches}


# ── evaluation ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:

    model.eval()
    total_loss, total_r, n_batches = 0.0, 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = criterion(pred, y)
        total_loss += loss.item()
        total_r    += pearson_r_batch(pred, y)
        n_batches  += 1

    return {"loss": total_loss / n_batches, "pearson_r": total_r / n_batches}


# ── full training loop ────────────────────────────────────────────────────────
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int = 50,
    lr: float = 5e-4,
    weight_decay: float = 1e-5,
    patience: int = 10,
    checkpoint_path: Optional[str] = None,
    run_name: str = "model",
) -> Dict:

    print(f"\n{'='*60}")
    print(f"  Training: {run_name}")
    print(f"  Parameters: {count_parameters(model):,}")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    history = {"train_loss": [], "train_r": [], "val_loss": [], "val_r": []}
    best_val_r  = -np.inf
    epochs_without_improvement = 0

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics   = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_r"].append(train_metrics["pearson_r"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_r"].append(val_metrics["pearson_r"])

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:3d}/{n_epochs} | "
            f"Train loss {train_metrics['loss']:.4f} r {train_metrics['pearson_r']:.4f} | "
            f"Val loss {val_metrics['loss']:.4f} r {val_metrics['pearson_r']:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_metrics["pearson_r"] > best_val_r:
            best_val_r = val_metrics["pearson_r"]
            epochs_without_improvement = 0
            if checkpoint_path:
                torch.save(model.state_dict(), checkpoint_path)
                print(f"    ✓ Saved checkpoint (val r = {best_val_r:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    print(f"\n  Best val Pearson r: {best_val_r:.4f}")
    return history


# ── ablation runner ───────────────────────────────────────────────────────────
ABLATION_CONFIGS = [
    # name,                  n_blocks, dropout, use_batchnorm (via dropout proxy)
    {"name": "depth_2",      "n_blocks": 2, "dropout": 0.1},
    {"name": "depth_4",      "n_blocks": 4, "dropout": 0.1},   # default
    {"name": "no_dropout",   "n_blocks": 4, "dropout": 0.0},
]


def run_ablation(
    n_tracks: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    results_dir: str = "results",
    n_epochs: int = 30,
) -> List[Dict]:

    os.makedirs(results_dir, exist_ok=True)
    criterion = nn.MSELoss()
    all_results = []

    for cfg in ABLATION_CONFIGS:
        name = cfg["name"]
        print(f"\n{'─'*50}")
        print(f"  Ablation: {name}")

        model = DeepDilatedCNN(
            n_tracks=n_tracks,
            n_blocks=cfg["n_blocks"],
            dropout=cfg["dropout"],
        )
        checkpoint_path = os.path.join(results_dir, f"ablation_{name}.pt")

        history = train_model(
            model, train_loader, val_loader, device,
            n_epochs=n_epochs,
            checkpoint_path=checkpoint_path,
            run_name=name,
        )

        # Load best checkpoint and evaluate on test set
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.to(device)
        test_metrics = evaluate(model, test_loader, criterion, device)

        result = {
            "name":           name,
            "n_blocks":       cfg["n_blocks"],
            "dropout":        cfg["dropout"],
            "best_val_r":     max(history["val_r"]),
            "test_pearson_r": test_metrics["pearson_r"],
            "test_mse":       test_metrics["loss"],
        }
        all_results.append(result)
        print(f"  Test Pearson r: {result['test_pearson_r']:.4f}")

    # Save results table
    results_path = os.path.join(results_dir, "ablation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAblation results saved to {results_path}")

    # Print summary table
    print(f"\n{'Name':<20} {'Blocks':>6} {'Dropout':>8} {'Val r':>8} {'Test r':>8}")
    print("─" * 55)
    for r in all_results:
        print(f"{r['name']:<20} {r['n_blocks']:>6} {r['dropout']:>8.2f} "
              f"{r['best_val_r']:>8.4f} {r['test_pearson_r']:>8.4f}")

    return all_results


if __name__ == "__main__":
    print("train.py loaded. Import train_model or run_ablation to use.")
