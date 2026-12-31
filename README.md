# DNA Accessibility Prediction

Deep learning models that predict chromatin accessibility (ATAC-seq read coverage) directly from raw DNA sequence in *Arabidopsis thaliana*, plus a transfer-learning experiment on enhancer prediction.

Built for CS425 (Machine Learning for Computational Genomics) at Colorado State University.

![Validation curves for both models](results/figures/training_curves.png)

## The problem

Chromatin accessibility tells you which parts of a genome are open for transcription factors to bind, and it is measured experimentally with ATAC-seq. Predicting it from sequence alone tests whether a model has learned the regulatory grammar in the DNA itself.

The models take a 1,024 bp one-hot encoded sequence window and predict log1p-normalized coverage across 10 ATAC-seq experiments at once. Chromosomes 1–3 are used for training, chromosome 4 for validation, and **chromosome 5 is held out** as the test set, so no position the model is scored on was seen during training.

## Results

### Accessibility prediction (held-out chromosome 5)

| Model | Parameters | Test Pearson r | Test MSE |
|---|---|---|---|
| ShallowCNN (baseline) | 187,402 | 0.158 | 0.325 |
| **DeepDilatedCNN** | 402,442 | **0.240** | **0.310** |

The dilated model beat the baseline by **52%** in correlation. The baseline's receptive field is about 11 bp, while four dilated residual blocks (dilation 1 → 2 → 4 → 8) widen it to several hundred base pairs. Regulatory elements such as transcription factor binding sites act over exactly those distances, which is where the gain comes from.

Both models were still improving at epoch 5 with no sign of overfitting, so these numbers are a floor rather than a ceiling.

![Model comparison](results/figures/model_comparison.png)

### Ablation study

Varying one architectural choice at a time, scored on chromosome 5:

| Configuration | Blocks | Dropout | Test Pearson r |
|---|---|---|---|
| depth_2 | 2 | 0.1 | 0.177 |
| **depth_4** | 4 | 0.1 | **0.242** |
| no_dropout | 4 | 0.0 | 0.229 |

**Depth is the dominant factor.** Going from 2 to 4 dilated blocks gained 34%, while removing dropout cost only about 5%. Regularization helps, but receptive field is what matters.

![Ablation results](results/figures/ablation_results.png)

### Transfer learning: a negative result

Does an accessibility model learn representations that transfer to enhancer prediction? Two models were trained on 45,714 labeled *Arabidopsis* enhancer regions:

| Model | Trainable parameters | Test Pearson r | Test MSE |
|---|---|---|---|
| Frozen pretrained trunk + MLP head | 16,641 | 0.620 | 0.062 |
| **Same architecture, trained from scratch** | 419,083 | **0.790** | **0.035** |

**Transfer learning lost by 0.17.** Freezing the whole trunk was too restrictive: the scratch model could tune every weight to the enhancer signal, while the transfer model was stuck with features optimized for a different objective. Partial unfreezing or fine-tuning the trunk at a low learning rate would be the obvious next experiment.

The frozen trunk still reached r = 0.620 on 16,641 trainable parameters, so the accessibility features do carry real regulatory signal; they just aren't a substitute for task-specific training here.

![Transfer learning comparison](results/figures/transfer_comparison.png)

### What the filters learned

The first convolutional layer's filters were converted into position weight matrices by collecting the top-100 input patches that most strongly activated each one, then rendered as sequence logos. The output is written in MEME format so it can be matched against the JASPAR plant motif database with TOMTOM.

![First-layer filter logos](results/figures/filter_logos.png)

## Architecture

**ShallowCNN (baseline):** two convolutional layers, no normalization, dilation, or residual connections.

**DeepDilatedCNN (main model):**
- A convolutional stem (128 filters, width 11) that reads short sequence motifs
- Four dilated residual blocks at dilations 1, 2, 4, and 8, each with BatchNorm, GELU, and dropout
- A pointwise output head producing per-base coverage for all 10 tracks

The design follows the Basenji approach: stack dilated convolutions so the receptive field grows exponentially with depth while the parameter count grows only linearly.

**EnhancerHead / TransferModel:** a lightweight MLP head over the pooled trunk output, used for the transfer experiment with the trunk either frozen or trainable.

## Project Structure

```
dna-accessibility-cnn/
├── notebooks/
│   └── Final_Report.ipynb      # Full run with outputs, figures, and written analysis
├── scripts/
│   ├── data_pipeline.py        # Genome tiling, one-hot encoding, BigWig coverage, Dataset
│   ├── models.py               # ShallowCNN, DeepDilatedCNN, EnhancerHead, TransferModel
│   ├── train.py                # Training loop, early stopping, evaluation, ablation runner
│   ├── transfer_learning.py    # Enhancer prediction experiments
│   ├── filter_analysis.py      # PWM extraction, MEME output, sequence logos
│   └── visualize.py            # Plotting utilities
├── results/figures/            # Figures from the run above
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- A CUDA GPU is strongly recommended. The run above used an NVIDIA RTX 3090; each epoch took 75–85 seconds.
- `pyBigWig` needs libcurl: `sudo apt-get install libcurl4-openssl-dev` on Ubuntu, `brew install curl` on macOS.

```bash
pip install -r requirements.txt
```

### Data

The data files are not in this repository because of their size. Place them in a `data/` directory:

| File | What it is |
|---|---|
| `TAIR10_chr_all.fas` | *Arabidopsis* TAIR10 reference genome |
| `metadata.csv` | Experiment metadata (`accession`, `tissue`, `bw_path`) |
| `bigwigs/*.bw` | ATAC-seq coverage files |
| `arabidopsis_enhancers.csv` | Enhancer labels (`Chromosome`, `Start`, `End`, `Label`) |
| `JASPAR2024_CORE_plants.meme` | JASPAR plant motifs, for TOMTOM matching |

### Running

Open `notebooks/Final_Report.ipynb` and run it from the top. Edit the `CONFIG` cell first if your data lives elsewhere.

Approximate runtimes on one GPU at the settings in the notebook: about 7 minutes per model for 5 epochs, 20 minutes for the ablation study, 15 minutes for the transfer experiment, and a few minutes for filter analysis.

### Motif matching (optional)

After filter analysis writes `results/filters/filters.meme`, match the learned filters against JASPAR using the MEME suite:

```bash
tomtom -oc results/filters/tomtom_out \
       results/filters/filters.meme \
       data/JASPAR2024_CORE_plants.meme
```

## Possible Improvements

- Train longer. Both models were still improving at epoch 5.
- Use a denser stride. The run above used a 4,096 bp stride over 1,024 bp windows, so most of the genome went unseen each epoch.
- Fine-tune the trunk instead of freezing it entirely for the transfer task.
- Use longer input windows to capture more distal regulatory elements.

## Author

**Liam Beebe**: [GitHub](https://github.com/lhbeebe) · [LinkedIn](https://www.linkedin.com/in/liam-beebe-082b4b35a)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
