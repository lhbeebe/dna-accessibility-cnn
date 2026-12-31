import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.stats import pearsonr
from typing import Dict, Optional, Tuple

from scripts.models import DeepDilatedCNN, EnhancerHead, TransferModel, count_parameters

try:
    from pyfaidx import Fasta
except ImportError:
    raise ImportError("pip install pyfaidx")


BASES = {"A": 0, "C": 1, "G": 2, "T": 3}


def one_hot_encode(seq: str) -> np.ndarray:
    """Encode a DNA string as a (4, L) float32 array."""
    L = len(seq)
    enc = np.zeros((4, L), dtype=np.float32)
    for i, b in enumerate(seq.upper()):
        idx = BASES.get(b, -1)
        if idx >= 0:
            enc[idx, i] = 1.0
    return enc


# ── dataset ───────────────────────────────────────────────────────────────────
class EnhancerDataset(Dataset):

    def __init__(self, df: pd.DataFrame, fasta_path: str, seq_len: int = 1024):
        self.df       = df.reset_index(drop=True)
        self.genome   = Fasta(fasta_path)
        self.seq_len  = seq_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row    = self.df.iloc[idx]
        chrom  = str(row["chrom"])
        center = int((row["start"] + row["end"]) // 2)
        half   = self.seq_len // 2
        start  = max(0, center - half)
        end    = start + self.seq_len

        seq = str(self.genome[chrom][start:end]).upper()
        # Pad if sequence shorter than seq_len (edge of chromosome)
        if len(seq) < self.seq_len:
            seq = seq + "N" * (self.seq_len - len(seq))

        x = torch.from_numpy(one_hot_encode(seq))                      # (4, L)
        y = torch.tensor(np.log1p(float(row["activity"])), dtype=torch.float32)
        return x, y


def load_enhancer_data(
    enhancer_csv: str,
    fasta_path: str,
    seq_len: int = 1024,
    batch_size: int = 32,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    df = pd.read_csv(enhancer_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"chrom", "start", "end", "activity"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Enhancer CSV missing columns: {missing}")

    dataset  = EnhancerDataset(df, fasta_path, seq_len)
    n        = len(dataset)
    n_test   = max(1, int(n * test_frac))
    n_val    = max(1, int(n * val_frac))
    n_train  = n - n_val - n_test

    gen      = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test],
                                             generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Enhancer dataset: {n_train} train / {n_val} val / {n_test} test")
    return train_loader, val_loader, test_loader


# ── training for scalar regression ───────────────────────────────────────────
def train_enhancer_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int = 30,
    lr: float = 1e-3,
    patience: int = 8,
    checkpoint_path: Optional[str] = None,
    run_name: str = "enhancer",
) -> Dict:
    """Train and validate an enhancer activity regression model."""
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    print(f"\n{'='*55}")
    print(f"  Training: {run_name}")
    print(f"  Trainable params: {count_parameters(model):,}")
    print(f"{'='*55}")

    history = {"train_loss": [], "val_loss": [], "val_r": []}
    best_val_r = -np.inf
    patience_ctr = 0

    for epoch in range(1, n_epochs + 1):

        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                pred = model(x).squeeze(1).cpu().numpy()
                val_preds.extend(pred)
                val_targets.extend(y.numpy())
        val_r, _ = pearsonr(val_preds, val_targets)

        train_loss = total_loss / len(train_loader)
        history["train_loss"].append(train_loss)
        history["val_r"].append(float(val_r))

        print(f"  Epoch {epoch:3d}/{n_epochs} | train loss {train_loss:.4f} | val r {val_r:.4f}")

        if val_r > best_val_r:
            best_val_r = val_r
            patience_ctr = 0
            if checkpoint_path:
                torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    print(f"  Best val Pearson r: {best_val_r:.4f}")
    return history


@torch.no_grad()
def test_enhancer_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict:
    """Evaluate a scalar regression model on the test set."""
    model.eval()
    model.to(device)
    preds, targets = [], []
    for x, y in test_loader:
        x    = x.to(device)
        pred = model(x).squeeze(1).cpu().numpy()
        preds.extend(pred)
        targets.extend(y.numpy())
    r, p = pearsonr(preds, targets)
    mse  = float(np.mean((np.array(preds) - np.array(targets)) ** 2))
    return {"pearson_r": float(r), "p_value": float(p), "mse": mse}


# ── main experiment ───────────────────────────────────────────────────────────
def run_transfer_experiment(
    trunk_checkpoint: str,
    fasta_path: str,
    enhancer_csv: str,
    device: torch.device,
    n_tracks: int = 1,
    seq_len: int = 1024,
    out_dir: str = "results/transfer",
    n_epochs: int = 30,
) -> Dict:

    os.makedirs(out_dir, exist_ok=True)

    # Load data
    train_loader, val_loader, test_loader = load_enhancer_data(
        enhancer_csv, fasta_path, seq_len=seq_len
    )

    results = {}

    # ── A: transfer learning ──────────────────────────────────────────────────
    print("\n[ A ] Transfer learning — frozen pretrained trunk")
    pretrained_trunk = DeepDilatedCNN(n_tracks=n_tracks)
    pretrained_trunk.load_state_dict(
        torch.load(trunk_checkpoint, map_location=device)
    )
    head          = EnhancerHead(trunk_channels=128)
    transfer_model = TransferModel(pretrained_trunk, head, freeze_trunk=True)

    transfer_ckpt = os.path.join(out_dir, "transfer_model.pt")
    history_A = train_enhancer_model(
        transfer_model, train_loader, val_loader, device,
        n_epochs=n_epochs,
        checkpoint_path=transfer_ckpt,
        run_name="Transfer (frozen trunk)",
    )
    transfer_model.load_state_dict(torch.load(transfer_ckpt, map_location=device))
    test_A = test_enhancer_model(transfer_model, test_loader, device)
    results["transfer_learning"] = {**test_A, "history": history_A}
    print(f"  Test Pearson r: {test_A['pearson_r']:.4f}")

    # ── B: train from scratch ─────────────────────────────────────────────────
    print("\n[ B ] CNN trained from scratch on enhancer data")
    scratch_trunk = DeepDilatedCNN(n_tracks=n_tracks)   # fresh weights
    scratch_head  = EnhancerHead(trunk_channels=128)
    scratch_model = TransferModel(scratch_trunk, scratch_head, freeze_trunk=False)

    scratch_ckpt = os.path.join(out_dir, "scratch_model.pt")
    history_B = train_enhancer_model(
        scratch_model, train_loader, val_loader, device,
        n_epochs=n_epochs,
        checkpoint_path=scratch_ckpt,
        run_name="Scratch CNN",
    )
    scratch_model.load_state_dict(torch.load(scratch_ckpt, map_location=device))
    test_B = test_enhancer_model(scratch_model, test_loader, device)
    results["scratch"] = {**test_B, "history": history_B}
    print(f"  Test Pearson r: {test_B['pearson_r']:.4f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*45}")
    print(f"  Transfer learning test r : {test_A['pearson_r']:.4f}")
    print(f"  Scratch CNN test r       : {test_B['pearson_r']:.4f}")
    delta = test_A['pearson_r'] - test_B['pearson_r']
    direction = "benefit" if delta > 0 else "no benefit"
    print(f"  Δ = {delta:+.4f}  →  transfer learning shows {direction}")
    print(f"{'─'*45}")

    results_path = os.path.join(out_dir, "transfer_results.json")
    with open(results_path, "w") as f:
        # Remove non-serialisable history lists for clean JSON
        clean = {
            k: {kk: vv for kk, vv in v.items() if kk != "history"}
            for k, v in results.items()
        }
        json.dump(clean, f, indent=2)
    print(f"Results saved to {results_path}")

    return results


if __name__ == "__main__":
    print("transfer_learning.py loaded. Call run_transfer_experiment() to run Task 2.")
