import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional

try:
    import pyBigWig
except ImportError:
    raise ImportError("Install pyBigWig:  pip install pyBigWig")

try:
    from pyfaidx import Fasta
except ImportError:
    raise ImportError("Install pyfaidx:  pip install pyfaidx")


NUCLEOTIDE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3, "N": -1}
TRAIN_CHROMS   = ["Chr1", "Chr2", "Chr3", "Chr4"]
VAL_CHROMS     = ["Chr4"]          # last 10% of chr4 used for validation
TEST_CHROMS    = ["Chr5"]


def one_hot_encode(sequence: str) -> np.ndarray:

    L = len(sequence)
    encoding = np.zeros((4, L), dtype=np.float32)
    for i, base in enumerate(sequence):
        idx = NUCLEOTIDE_MAP.get(base.upper(), -1)
        if idx >= 0:
            encoding[idx, i] = 1.0
    return encoding


def extract_coverage(bw_path: str, chrom: str, start: int, end: int) -> np.ndarray:

    bw = pyBigWig.open(bw_path)
    vals = bw.values(chrom, start, end, numpy=True)
    bw.close()
    vals = np.nan_to_num(vals, nan=0.0).astype(np.float32)
    return np.log1p(vals)

def tile_chromosome(chrom_len: int, window_size: int, stride: int) -> List[Tuple[int, int]]:

    windows = []
    start = 0
    while start + window_size <= chrom_len:
        windows.append((start, start + window_size))
        start += stride
    return windows


class GenomeDataset(Dataset):

    def __init__(
        self,
        fasta_path: str,
        bw_paths: List[str],
        chromosomes: List[str],
        window_size: int = 1024,
        stride: int = 512,
        cache_dir: Optional[str] = None,
    ):
        self.fasta_path  = fasta_path
        self.bw_paths    = bw_paths
        self.chromosomes = chromosomes
        self.window_size = window_size
        self.stride      = stride
        self.cache_dir   = cache_dir

        self.genome = Fasta(fasta_path)
        self.windows: List[Tuple[str, int, int]] = []  # (chrom, start, end)
        self._build_window_index()

    def _build_window_index(self):
        for chrom in self.chromosomes:
            if chrom not in self.genome:
                print(f"Warning: {chrom} not found in FASTA, skipping.")
                continue
            chrom_len = len(self.genome[chrom])
            for start, end in tile_chromosome(chrom_len, self.window_size, self.stride):
                self.windows.append((chrom, start, end))
        print(f"  Built index: {len(self.windows):,} windows across {self.chromosomes}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chrom, start, end = self.windows[idx]

        seq = str(self.genome[chrom][start:end])
        x   = torch.from_numpy(one_hot_encode(seq))            # (4, L)

        tracks = []
        for bw_path in self.bw_paths:
            cov = extract_coverage(bw_path, chrom, start, end)  # (L,)
            tracks.append(cov)
        y = torch.from_numpy(np.stack(tracks, axis=0))         # (n_tracks, L)

        return x, y


def build_dataloaders(
    fasta_path: str,
    bw_paths: List[str],
    window_size: int = 1024,
    stride: int = 512,
    batch_size: int = 32,
    num_workers: int = 4,
    cache_dir: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    print("Building train dataset (Chr1–3)...")
    train_ds = GenomeDataset(fasta_path, bw_paths, ["Chr1", "Chr2", "Chr3"],
                             window_size, stride, cache_dir)

    print("Building validation dataset (Chr4)...")
    chr4_ds = GenomeDataset(fasta_path, bw_paths, ["Chr4"],
                            window_size, stride, cache_dir)
    val_size  = max(1, int(0.1 * len(chr4_ds)))
    train_chr4_size = len(chr4_ds) - val_size
    train_chr4, val_ds = torch.utils.data.random_split(
        chr4_ds, [train_chr4_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Combine Chr1-3 + 90% of Chr4 for training
    full_train_ds = torch.utils.data.ConcatDataset([train_ds, train_chr4])

    print("Building test dataset (Chr5 — held out)...")
    test_ds = GenomeDataset(fasta_path, bw_paths, ["Chr5"],
                            window_size, stride, cache_dir)

    train_loader = DataLoader(full_train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"\nDataLoader sizes:")
    print(f"  Train : {len(full_train_ds):,} windows")
    print(f"  Val   : {len(val_ds):,} windows")
    print(f"  Test  : {len(test_ds):,} windows")

    return train_loader, val_loader, test_loader


def load_metadata(metadata_path: str, bw_dir: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(metadata_path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"accession", "tissue", "bw_path"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV is missing columns: {missing}")

    if bw_dir is not None:
        df["bw_path"] = df["bw_path"].apply(
            lambda p: os.path.join(bw_dir, os.path.basename(p))
        )

    missing_files = [p for p in df["bw_path"] if not os.path.exists(p)]
    if missing_files:
        print(f"Warning: {len(missing_files)} BigWig file(s) not found:")
        for f in missing_files[:5]:
            print(f"  {f}")

    return df


if __name__ == "__main__":
    # Quick smoke test with dummy data
    print("data_pipeline.py loaded successfully.")
    print("To run: call build_dataloaders() with your FASTA and BigWig paths.")
