import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# ── helpers ───────────────────────────────────────────────────────────────────
class ConvBnGelu(nn.Module):
    """Conv1d → BatchNorm → GELU activation block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size,
                      dilation=dilation, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualDilatedBlock(nn.Module):


    def __init__(self, channels: int, kernel_size: int = 3,
                 dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.conv1 = ConvBnGelu(channels, channels, kernel_size,
                                dilation=dilation, dropout=dropout)
        self.conv2 = ConvBnGelu(channels, channels, kernel_size,
                                dilation=1, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


# ── model 1: shallow CNN baseline ────────────────────────────────────────────
class ShallowCNN(nn.Module):


    def __init__(self, n_tracks: int, seq_len: int = 1024,
                 n_filters: int = 128, kernel_size: int = 11):
        super().__init__()
        self.n_tracks = n_tracks
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(4, n_filters, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size, padding=padding)
        self.head  = nn.Conv1d(n_filters, n_tracks, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 4, seq_len)
        Returns:
            (batch, n_tracks, seq_len)
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.head(x)


# ── model 2: deep dilated CNN ─────────────────────────────────────────────────
class DeepDilatedCNN(nn.Module):

    def __init__(
        self,
        n_tracks: int,
        seq_len: int = 1024,
        stem_filters: int = 128,
        n_blocks: int = 4,
        dilation_rates: Optional[List[int]] = None,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_tracks = n_tracks

        if dilation_rates is None:
            dilation_rates = [2 ** i for i in range(n_blocks)]
        assert len(dilation_rates) == n_blocks, \
            "dilation_rates length must equal n_blocks"

        # ── stem: large-kernel conv to pick up motif-length patterns ──────────
        self.stem = nn.Sequential(
            nn.Conv1d(4, stem_filters, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(stem_filters),
            nn.GELU(),
        )

        # ── dilated residual tower ────────────────────────────────────────────
        self.blocks = nn.ModuleList([
            ResidualDilatedBlock(stem_filters, kernel_size,
                                 dilation=d, dropout=dropout)
            for d in dilation_rates
        ])

        # ── pointwise output head ─────────────────────────────────────────────
        self.head = nn.Conv1d(stem_filters, n_tracks, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

    def get_trunk_output(self, x: torch.Tensor) -> torch.Tensor:

        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return x


# ── task 2: enhancer head ─────────────────────────────────────────────────────
class EnhancerHead(nn.Module):

    def __init__(self, trunk_channels: int, hidden_dim: int = 128,
                 dropout: float = 0.2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(trunk_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, trunk_features: torch.Tensor) -> torch.Tensor:

        x = self.pool(trunk_features)   # (batch, channels, 1)
        return self.mlp(x)              # (batch, 1)


class TransferModel(nn.Module):

    def __init__(self, trunk: DeepDilatedCNN, head: EnhancerHead,
                 freeze_trunk: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head  = head
        if freeze_trunk:
            for param in self.trunk.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.trunk.get_trunk_output(x)
        return self.head(features)


# ── model factory ─────────────────────────────────────────────────────────────
def build_model(model_name: str, n_tracks: int, **kwargs) -> nn.Module:

    if model_name == "shallow":
        return ShallowCNN(n_tracks=n_tracks, **kwargs)
    elif model_name == "deep":
        return DeepDilatedCNN(n_tracks=n_tracks, **kwargs)
    else:
        raise ValueError(f"Unknown model '{model_name}'. Choose 'shallow' or 'deep'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Sanity check: forward pass through both models
    batch, seq_len, n_tracks = 4, 1024, 8

    x = torch.randn(batch, 4, seq_len)

    shallow = ShallowCNN(n_tracks=n_tracks, seq_len=seq_len)
    out = shallow(x)
    assert out.shape == (batch, n_tracks, seq_len), f"ShallowCNN output shape mismatch: {out.shape}"
    print(f"ShallowCNN     : {count_parameters(shallow):,} params | output {tuple(out.shape)}")

    deep = DeepDilatedCNN(n_tracks=n_tracks, seq_len=seq_len, n_blocks=4)
    out = deep(x)
    assert out.shape == (batch, n_tracks, seq_len), f"DeepDilatedCNN output shape mismatch: {out.shape}"
    print(f"DeepDilatedCNN : {count_parameters(deep):,} params | output {tuple(out.shape)}")

    # Transfer learning check
    head    = EnhancerHead(trunk_channels=128)
    transfer = TransferModel(trunk=deep, head=head, freeze_trunk=True)
    out_enh = transfer(x)
    assert out_enh.shape == (batch, 1)
    print(f"TransferModel  : {count_parameters(transfer):,} trainable params | output {tuple(out_enh.shape)}")
    print("\nAll model forward passes passed.")
