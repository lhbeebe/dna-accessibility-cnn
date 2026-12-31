import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Tuple, Optional

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
except ImportError:
    raise ImportError("pip install matplotlib")

try:
    import logomaker
except ImportError:
    raise ImportError("pip install logomaker")

try:
    import pandas as pd
except ImportError:
    raise ImportError("pip install pandas")


BASES = ["A", "C", "G", "T"]


# ── step 1: collect top-activating patches ────────────────────────────────────
@torch.no_grad()
def collect_filter_activations(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_filters: Optional[int] = None,
    top_k: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:

    model.eval()
    model.to(device)

    # Grab the first conv layer from the stem
    stem_conv: nn.Conv1d = model.stem[0]
    kernel_size = stem_conv.kernel_size[0]
    n_all_filters = stem_conv.out_channels
    if n_filters is None:
        n_filters = n_all_filters

    # Storage: for each filter keep (activation_value, patch_array)
    best: List[List[Tuple[float, np.ndarray]]] = [[] for _ in range(n_filters)]

    activations_store = {}

    def hook_fn(module, input, output):
        activations_store["out"] = output.detach().cpu()

    handle = stem_conv.register_forward_hook(hook_fn)

    for x, _ in loader:
        x = x.to(device)
        _ = model.stem(x)  # triggers hook

        acts  = activations_store["out"].numpy()   # (B, n_filters, L)
        x_cpu = x.detach().cpu().numpy()           # (B, 4, L)

        for f in range(n_filters):
            filter_acts = acts[:, f, :]            # (B, L)
            # Find position of maximum activation in each sequence
            max_pos = filter_acts.argmax(axis=1)   # (B,)
            max_val = filter_acts.max(axis=1)      # (B,)

            for b in range(x_cpu.shape[0]):
                pos  = int(max_pos[b])
                val  = float(max_val[b])
                # Extract the patch centred on that position
                half = kernel_size // 2
                start = max(0, pos - half)
                end   = start + kernel_size
                if end > x_cpu.shape[2]:
                    continue
                patch = x_cpu[b, :, start:end]     # (4, kernel_size)
                best[f].append((val, patch))

    handle.remove()

    # Keep top-K per filter
    patches_out  = np.zeros((n_filters, top_k, 4, kernel_size), dtype=np.float32)
    max_acts_out = np.zeros((n_filters, top_k), dtype=np.float32)

    for f in range(n_filters):
        sorted_items = sorted(best[f], key=lambda t: t[0], reverse=True)[:top_k]
        for k, (val, patch) in enumerate(sorted_items):
            if patch.shape[1] == kernel_size:
                patches_out[f, k]  = patch
                max_acts_out[f, k] = val

    return patches_out, max_acts_out

def patches_to_pwm(patches: np.ndarray, pseudocount: float = 0.01) -> np.ndarray:

    # Sum over top_k patches to get counts
    counts = patches.sum(axis=0)                      # (4, kernel_size)
    counts = counts + pseudocount
    freq   = counts / counts.sum(axis=0, keepdims=True)  # normalise per position
    logodds = np.log2(freq / 0.25)                    # log-odds vs uniform bg
    return logodds.T                                  # (kernel_size, 4)


def write_meme_file(pwms: List[np.ndarray], out_path: str, filter_ids: Optional[List[int]] = None):

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with open(out_path, "w") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= ACGT\n\n")
        f.write("strands: + -\n\n")
        f.write("Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n")

        for i, pwm in enumerate(pwms):
            fid = filter_ids[i] if filter_ids else i
            f.write(f"MOTIF filter_{fid}\n")
            f.write(f"letter-probability matrix: alength= 4 w= {len(pwm)} nsites= 100 E= 0\n")
            for row in pwm:
                # row must be frequencies, not log-odds
                freq_row = np.exp2(row) * 0.25     # convert back to freq if log-odds
                freq_row = np.clip(freq_row, 1e-6, 1.0)
                freq_row /= freq_row.sum()
                f.write("  ".join(f"{v:.6f}" for v in freq_row) + "\n")
            f.write("\n")

    print(f"Wrote {len(pwms)} motifs to {out_path}")


# ── step 4: plot sequence logos ───────────────────────────────────────────────
def plot_filter_logos(
    pwms: List[np.ndarray],
    filter_ids: Optional[List[int]] = None,
    n_cols: int = 4,
    out_path: Optional[str] = None,
):

    n_filters = len(pwms)
    n_rows    = int(np.ceil(n_filters / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3, n_rows * 2))
    axes = np.array(axes).flatten()

    for i, pwm in enumerate(pwms):
        df = pd.DataFrame(pwm, columns=BASES)
        logomaker.Logo(df, ax=axes[i], color_scheme="classic")
        fid = filter_ids[i] if filter_ids else i
        axes[i].set_title(f"Filter {fid}", fontsize=9)
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    # Hide unused panels
    for j in range(len(pwms), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("First-layer convolutional filter PWMs", y=1.01, fontsize=12)
    plt.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved logo grid to {out_path}")
    else:
        plt.show()

    return fig


# ── main entry point ──────────────────────────────────────────────────────────
def run_filter_analysis(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: str = "results/filters",
    n_filters_to_analyse: int = 32,
    top_k: int = 100,
):

    os.makedirs(out_dir, exist_ok=True)
    print(f"\nRunning filter analysis on first {n_filters_to_analyse} filters...")

    # 1. Collect patches
    patches, max_acts = collect_filter_activations(
        model, loader, device,
        n_filters=n_filters_to_analyse,
        top_k=top_k,
    )
    print(f"Collected patches: shape {patches.shape}")

    # Rank filters by mean max activation (most active = most informative)
    mean_act  = max_acts.mean(axis=1)
    ranked    = np.argsort(mean_act)[::-1]

    # 2. Compute PWMs for top filters
    pwms      = []
    freq_pwms = []   # raw frequencies for MEME file
    for f in ranked:
        logodds  = patches_to_pwm(patches[f])
        pwms.append(logodds)
        # Also compute raw frequency version for MEME
        counts   = patches[f].sum(axis=0) + 0.01
        freq     = counts / counts.sum(axis=0, keepdims=True)
        freq_pwms.append(freq.T)

    # 3. Write MEME file
    meme_path = os.path.join(out_dir, "filters.meme")
    write_meme_file(freq_pwms, meme_path, filter_ids=ranked.tolist())

    # 4. Plot logos (top 16 most active filters)
    n_plot    = min(16, n_filters_to_analyse)
    logo_path = os.path.join(out_dir, "filter_logos.png")
    plot_filter_logos(pwms[:n_plot], filter_ids=ranked[:n_plot].tolist(), out_path=logo_path)

    # Save activation stats
    stats_path = os.path.join(out_dir, "filter_activation_stats.csv")
    stats = pd.DataFrame({
        "filter_id":    ranked,
        "mean_max_act": mean_act[ranked],
    })
    stats.to_csv(stats_path, index=False)
    print(f"Filter stats saved to {stats_path}")

    print(f"\nFilter analysis complete. Outputs in: {out_dir}")
    print(f"  To run TOMTOM (requires MEME suite):")
    print(f"  tomtom -oc {out_dir}/tomtom_out {meme_path} JASPAR2024_CORE_plants.meme")

    return pwms, ranked


if __name__ == "__main__":
    print("filter_analysis.py loaded. Call run_filter_analysis() with a trained model.")
