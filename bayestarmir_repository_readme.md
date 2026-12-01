# BayesTarMir

**BayesTarMir: Uncertainty-Aware, Translation-Invariant Prediction of MicroRNA Binding and Functional Repression**

Official repository accompanying the *Bioinformatics* manuscript and Supplementary Data (`Supplementary Methods` and `Tables S1–S8`).

---

## Overview

**BayesTarMir** (`800,348` parameters) is a multi-task deep learning framework for predicting physical Argonaute 2 (AGO2) microRNA–mRNA binding and functional transcript repression while quantifying epistemic uncertainty via Monte Carlo (MC) Dropout and **BALD Mutual Information**.

Key methodological features include:

- **Seed-Invariant 2D Base-Pairing + Sequence & Context Fusion:** Combines a 2D Watson–Crick/G–U base-pairing branch (`A–U = 1.0`, `G–C = 1.5`, `G–U = 0.5`; two $5 \times 5$ 2D convolutional layers, miRNA-axis max-pooling, LayerNorm) with multi-scale 1D nucleotide convolutions ($k \in \{3, 5, 7\}$), 4-head masked asymmetric UTR-to-miRNA cross-attention, a 2-layer BiLSTM (max + attention pooling), an 8-feature biophysical/positional context MLP ($\Delta G_{\text{duplex}}$, $\Delta G_{\text{open}}$, $\Delta\Delta G_{\text{net}}$, $10\text{ nt}$ upstream/downstream AU fractions, core GC content, relative $3'$ UTR position, and $\log$ $3'$ UTR length), and hierarchically coupled binding/repression heads:
  $$z_{\text{rep}} = z_{\text{rep,raw}} + \operatorname{softplus}(w_{\text{hier}}) \cdot \log \sigma(z_{\text{bind}})$$
- **Leakage-Free Partitioning & Translation Invariance:** Partitions `471,851` human interactions with zero conserved seed-family (`nt 2–8`) overlap and $80\%$ $3'$ UTR homology cluster separation across training (`304,586`), validation (`80,337`), and held-out test (`86,928`) splits, applying random $\pm 10\text{ nt}$ circular shifts (`torch.roll`) during training and strict-monotone Platt calibration on validation logits.
- **Uncertainty-Guided Selective Prioritization:** Runs $N = 30$ MC Dropout passes at inference time to compute calibrated posterior means ($\bar{p}_k$), epistemic standard deviations ($\sigma_{\text{epi},k}$), $95\%$ lower confidence bounds ($\text{LCB}_{95}$), and BALD Mutual Information for selective repression candidate prioritization.
- **Zero-Shot Cross-Mammalian Transfer:** Evaluates the human-trained checkpoint and `context_scaler.json` strictly zero-shot on a `12,000`-pair native-sequence *Mus musculus* (`mmu-*`) benchmark (`5,688` repression-masked pairs at `16.7%` prevalence) without target-species training, calibration, or threshold tuning.

---

## Key Benchmark Results (Manuscript Reference)

| Evaluation Cohort / Setting | Bind AUROC | Bind AUPRC | Repress AUROC | Repress AUPRC |
|---|---:|---:|---:|---:|
| **Human Unseen-Seed Test Set** (`n = 86,928` bind; `n = 3,996` repress) | **0.9074** | **0.8752** | **0.8829** | **0.6040** |
| **Human 3-Seed Stability** (`seeds 42, 102, 202`; Mean ± SD) | 0.9128 ± 0.0037 | 0.8949 ± 0.0097 | 0.9027 ± 0.0069 | 0.6542 ± 0.0291 |
| **Selective Repression (70% BALD MI Coverage, `n = 2,797`)** | — | — | **0.9153** | **0.6696** (+0.0658, $p < 0.001$) |
| **Selective Repression (85% BALD MI Coverage, `n = 3,397`)** | — | — | **0.9025** | **0.6398** (+0.0358) |
| **Zero-Shot *Mus musculus* Transfer** (`n = 12,000` bind; `n = 5,688` repress) | **0.8613** | **0.7910** | **0.9190** | **0.6584** (0.6817 @ 85% MI) |

> **Reproducibility Note:** Manuscript tables and figures correspond to the finalized reference checkpoint (`bayes_tarmir_unified_best.pt`) and saved prediction archives (`test_metrics.json`, `test_predictions.npz`). Re-training from scratch on different hardware or PyTorch/CUDA builds may introduce minor stochastic variance in early-stopping epochs.

---

## Repository & Pipeline Structure

| Stage / Script | Notebook | Description & Primary Outputs |
|---|---|---|
| `01_download_and_prep_data.py` | `bayestarmir-pipeline-01.ipynb` | Curates human mature miRNAs (`miRBase`), $3'$ UTR sequences (`TargetScan 8.0` / `Ensembl BioMart`), and experimentally validated interactions (`miRTarBase` / `OmniPath` / `Enrichr`) into pure-`ACGU` `60 nt` windows (`40 nt` core + `10 nt` flanks). Outputs `positive_interactions.csv/.parquet`, `human_mirna_sequences.csv`, and `dataset_integrity_report.json`. |
| `02_dataset_builder_and_hygiene.py` | `bayestarmir-pipeline-02.ipynb` | Generates 3-tier biological negatives, computes 8 biophysical features via `ViennaRNA`, clusters $3'$ UTRs at $\ge 80\%$ sequence identity, and builds leakage-free train/val/test splits (`train_dataset.*`, `val_dataset.*`, `test_dataset.*`, `context_scaler.json`, `split_integrity_report.json`). |
| `patch_repress_labels_mirtarbase.py` | `bayestarmir-pipeline-03.ipynb` | Extracts strong human functional repression labels from `miRTarBase_MTI.csv` and constructs semi-supervised `repress_mask` cohorts (`1x` weak-only binders + `4x` non-binders; `16.7%` prevalence). |
| `model_architecture.py` | `bayestarmir-pipeline-03.ipynb` | Defines `UnifiedBayesTarMir` (`800,348` parameters), `MultiScaleConvBlock`, and `UnifiedMiRNADataset` (supporting optional `augment_shift: int = 0`). |
| `03_train_and_evaluate.py` | `bayestarmir-pipeline-03.ipynb` | Trains `UnifiedBayesTarMir` with homoscedastic multi-task loss, fits validation Platt calibrators & F1 thresholds (`0.642` bind; `0.495` repress), and runs `N = 30` MC Dropout test evaluation (`bayes_tarmir_unified_best.pt`, `test_metrics.json`, `test_predictions.npz`). |
| `04_benchmark_and_ablations.py` | `bayestarmir-pipeline-04.ipynb` | Runs per-tier negative audits, position-matched `[24..29]` audits, and internal ablations/baselines (`Baseline_Context_MLP`, `Baseline_1D_CNN_BiLSTM`, `Ablation_No_2D_Pair`, `Ablation_No_Context`). |
| `04b_external_baselines.py` | `04b-external-baselines.ipynb` | Evaluates architecture-matched external comparators (`TargetScan8_Style_SeedCtx`, `miRAW_Style_DeepMLP`, `miRBind_Style_2D_CNN`, `MiRformer_Style_Transformer`) and 3-seed stability runs (`seeds 42, 102, 202`) with DeLong tests and bootstrap CIs. |
| `05_plot_figures.py` | `bayestarmir-pipeline-05.ipynb` | Generates 300 DPI publication figures (`PNG` + `PDF`), cross-attention heatmaps, summary tables, and the ranked top-500 candidate catalog (`bayes_tarmir_top500_predictions.csv`). |
| `08_posthoc_uncertainty_audit.py` | `08-posthoc-uncertainty-audit.ipynb` | Computes 15-bin reliability diagrams/ECE, multi-coverage BALD MI risk–coverage curves (`20%–100%`), paired bootstrap significance tests, and 3-seed selective summaries. |
| `08b_sota_overlap_benchmark.py` | `08b-sota-overlap-benchmark.ipynb` | Runs direct head-to-head overlap benchmarks against precomputed TargetScan 8.0 weighted `context++` scores (`Table S1`). |
| `02b_build_real_mouse_dataset.py` & `eval_mouse_transfer.py` | `02b-build-real-mouse-dataset.ipynb` | Builds the `12,000`-pair *Mus musculus* cohort with `ViennaRNA` + human `context_scaler.json` and runs zero-shot MC Dropout transfer evaluation (`Table 4`). |

---

## Installation

```bash
pip install torch numpy pandas scipy scikit-learn matplotlib openpyxl pyarrow requests ViennaRNA
```

---

## Quickstart Usage

### 1. Data Preparation & Leakage-Free Splitting
```bash
python 01_download_and_prep_data.py
python 02_dataset_builder_and_hygiene.py
python patch_repress_labels_mirtarbase.py
```

### 2. Model Training & Calibrated MC Dropout Evaluation
```bash
python 03_train_and_evaluate.py \
  --epochs 45 \
  --lr 8e-4 \
  --patience 10 \
  --mc_samples 30 \
  --augment_shift 10
```

### 3. Ablations, External Comparators, Uncertainty Audits & Mouse Transfer
```bash
python 04_benchmark_and_ablations.py --epochs 12 --mc_samples 20
python 04b_external_baselines.py --epochs 12 --mc_samples 20 --seeds 42 102 202
python 05_plot_figures.py
python 08_posthoc_uncertainty_audit.py
python 08b_sota_overlap_benchmark.py
python 02b_build_real_mouse_dataset.py --max_pos 6000
python eval_mouse_transfer.py --mc_samples 30 --batch_size 256
```

---

## Citation & Contact

If you use **BayesTarMir** in your research, please cite our *Bioinformatics* manuscript:

> Nguyen, T. N., My, T. H., & Dang, L. D. (2026). BayesTarMir: Uncertainty-Aware, Translation-Invariant Prediction of MicroRNA Binding and Functional Repression. *Bioinformatics*.

**Co-Corresponding Authors:**
- **Long Duc Dang** — VN-UK Institute for Research and Executive Education, The University of Danang, Da Nang, Vietnam (`long.dang@vnuk.edu.vn`, ORCID: `0000-0001-9018-260X`)
- **Tuan Ngoc Nguyen** — Group of Applied Research in Advanced Materials for Sustainable Development, Faculty of Applied Sciences, Ton Duc Thang University, Ho Chi Minh City, Vietnam (`nguyenngoctuan@tdtu.edu.vn`)