# Morpho-Bayesian Deconvolution — Change Log & Experimental Redesign

## Overview

This document records the methodological, algorithmic, generative modeling, and software engineering evolution of `morpho-deconv` across four major iterations:
1. **v1 Redesign**: Resolving ablation confounds (`M2_PLIP_Prior`, `M3_Isotropic_Graph`), closing the computer-vision H&E nuclear segmentation loop, and modeling lateral mRNA bleed-through across anatomical and $\text{A}\beta$ plaque boundaries.
2. **v2 Audit Fixes & Realistic Simulator**: Eliminating ground-truth bleed-rate leakage in `M4_Morpho_Bayesian`, adding `--realism realistic` to break the "inverse crime", and introducing the first PyTorch Variational Empirical Bayes diffusion module (`M6a`, `M6b`, `M6`).
3. **v3.0.0 Publication-Grade Build**: Eliminating *all* hand-tuned evaluation heuristics and train/eval physics mismatches in `LearnedBleedModel`, introducing exact Müller (2013) / MacKinnon-White HC1 Bayesian sandwich HPD credible intervals, adding a 4-regime OOD robustness stress suite, adding real 10x Visium Space Ranger / AnnData `.h5ad` + H&E vision loaders, packaging into `src/morpho_deconv/` with CLI (`morpho-deconv`), adding spatial tissue maps, and verifying scientific validity via automated `pytest` tests.
4. **v3.1.0 Empirical & Algorithmic Release (Current)**: Adding real 10x Mouse Brain Visium full-slide demonstration (`V1_Mouse_Brain_Sagittal_Anterior`, 2,695 spots in 43.3s CPU), Stage-2c post-unmixing `(sigma_n, sigma_y)` Empirical Bayes recalibration + gentle `beta_mlp` pre-activation L2 regularization, external baselines (`Ext_NNLS`, `Ext_SpotClean_2Step`), mixed-precision `float32` + sparse COO GMRF + `--workers` multi-seed parallelism, and GitHub Actions CI.

---

## Part I — v3.1.0 Upgrades (Empirical, Algorithmic & Engineering)

### 1. Algorithmic Refinements in `LearnedBleedModel` ([`learned.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/learned.py))
* **Stage-2c Post-Unmixing Cytometry & Capture Calibration**: Added a 60-step post-unmixing Empirical Bayes refinement pass updating `log_sigma_n`, `log_sigma_y`, and local `(m, v)` with the learned lateral diffusion operator $M(\beta, K)$ active (within physically grounded bounds $\sigma_n \in [0.06, 0.12]$, $\sigma_y \in [0.45, 0.85]$). This reduced `M6` cell-count error from `1.3662` $\to$ `1.1542` (`r_Cells`: `0.9662` $\to$ `0.9754`) while simultaneously improving `MAE_27` (`0.0105` $\to$ `0.0104`), `MAE_Boundary` (`0.0106` $\to$ `0.0104`), and the `M6` vs. `M6b` gain (`-3.19%` $\to$ `-4.33%`).
* **Gentle Pre-Activation L2 Regularization on `beta_mlp`**: Added `reg_pre = 0.008 * G * sum(raw_z^2)` in Step 2b, eliminating horizontal `tanh` rail saturation in learned vs. true $\beta$ diagnostics while preserving strong blind recovery (`Spearman_beta = 0.656` on `5xFAD`, `0.609` on `WT`) and cleanly zeroing out false-positive `WT` subiculum bleed (`-0.0005` vs. `5xFAD +0.0571`).

### 2. External Baselines ([`classical.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/classical.py), [`benchmark.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/benchmark.py))
* Added **`Ext_NNLS`** (non-negative least squares deconvolution on UMI-scaled reference signatures) and **`Ext_SpotClean_2Step`** (leak-free two-step SpotClean-style decontamination estimating ambient + global isotropic bleed strictly from observable tissue + off-tissue glass spots, followed by Tikhonov-regularized count decontamination and NB deconvolution) across both the 12-model LOSO-CV benchmark and the 4-regime OOD stress suite, plus zero-leakage `pytest` checks.

### 3. Speed, Scalability & CI ([`learned.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/learned.py), [`benchmark.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/benchmark.py), [`ci.yml`](file:///C:/Users/dduck/morpho-bayesian-deconv/.github/workflows/ci.yml))
* Switched default training/inference tensors to `torch.float32` while preserving `torch.float64` strictly inside `laplace_covariance` for numerically exact $(C+1)\times(C+1)$ Müller (2013) HC1 sandwich matrix inversion.
* Converted `adj_gated` from a dense $S \times S$ matrix to sparse COO (`torch.sparse.mm` with $O(E)$ `gmrf_diag`).
* Added `--workers` multi-seed parallel execution via `ProcessPoolExecutor`, reducing full 3-seed $\times$ 4-fold LOSO-CV wall time from `280.1s` (10 models) to `147.3s` (12 models).
* Added GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `pytest -v` on Python 3.11 and 3.12.

### 4. Real 10x Mouse Brain Visium Empirical Demonstration ([`fetch_visium_mouse_brain.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/scripts/fetch_visium_mouse_brain.py))
* Ran full-slide deconvolution (`--max-spots 0`) on public 10x Genomics `V1_Mouse_Brain_Sagittal_Anterior` (**2,695 spots $\times$ 60 canonical lineage markers across 7 brain lineages**) in **43.3s on CPU**, saving [`results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_deconvolution.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_deconvolution.csv) and [`results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png).

---

## Part II — v3.1.0 Verified Multi-Seed Benchmark & OOD Stress Results

### 1. Held-Out Deconvolution Accuracy (3 Seeds $\times$ 4-Fold LOSO-CV, $n = 12$ Slide Folds, 12 Models, Realistic Mode)
From [`results_360/loso_cv_slide_metrics.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/loso_cv_slide_metrics.csv):

| Model | `MAE_27` | `JSD_27` | `MAE_9` | `MAE_Cells` | `r_Cells` | `MAE_Boundary` | `MAE_Interior` | `MAE_DAM` | `r_PIG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ext_NNLS`** *(external)* | 0.0178 | 0.0784 | 0.0407 | 5.9144 | 0.6568 | 0.0207 | 0.0156 | 0.0266 | 0.4672 |
| **`Ext_SpotClean_2Step`** *(external)* | 0.0128 | 0.0459 | 0.0269 | 4.4478 | 0.5807 | 0.0137 | 0.0121 | 0.0185 | 0.6407 |
| **`M0_Baseline`** | 0.0126 | 0.0451 | 0.0276 | 4.3450 | 0.6091 | 0.0147 | 0.0109 | 0.0181 | 0.6456 |
| **`M1_Cellpose_Prior`** | 0.0126 | 0.0467 | 0.0278 | 1.1059 | 0.9767 | 0.0147 | 0.0110 | 0.0173 | 0.6321 |
| **`M2_PLIP_Prior`** | 0.0125 | 0.0445 | 0.0273 | 4.5298 | 0.6109 | 0.0145 | 0.0109 | 0.0181 | 0.6476 |
| **`M3_Isotropic_Graph`** | 0.0128 | 0.0456 | 0.0287 | 4.2982 | 0.6384 | 0.0160 | 0.0102 | 0.0182 | 0.6465 |
| **`M4_Morpho_Bayesian`** *(leak-free)* | 0.0107 | 0.0333 | 0.0221 | **1.0317** | **0.9797** | 0.0111 | 0.0103 | 0.0152 | 0.6331 |
| **`M4_Oracle_Mixing`** *(upper bound)* | 0.0107 | 0.0332 | **0.0220** | 1.0356 | 0.9796 | 0.0110 | 0.0104 | 0.0153 | 0.6358 |
| **`M5_Permuted_Control`** | 0.0143 | 0.0571 | 0.0342 | 6.3041 | 0.0699 | 0.0170 | 0.0123 | 0.0208 | 0.5235 |
| **`M6a_Learned_NoUnmix`** | 0.0116 | 0.0382 | 0.0269 | 1.1269 | 0.9746 | 0.0137 | **0.0100** | 0.0137 | 0.7415 |
| **`M6b_Learned_GlobalKernel`** | 0.0108 | 0.0312 | 0.0236 | 1.1673 | 0.9756 | 0.0113 | 0.0105 | 0.0134 | 0.7519 |
| **`M6_Learned_MorphoKernel`** | **0.0104** | **0.0280** | 0.0224 | 1.1542 | 0.9754 | **0.0104** | 0.0103 | **0.0129** | **0.7532** |

### 2. Slide-Level Paired Hypothesis Tests ($n = 12$ Held-Out `(seed, slide)` Folds)
From [`results_360/slide_level_tests.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/slide_level_tests.csv):

| Metric | Model | Reference | `Mean_Delta` | `Pct_Change` | 95% Bootstrap CI | Wins | Exact Wilcoxon $p$ | $q_{\text{FDR}}$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`Ext_NNLS`** | **$-0.00747$** | **$-41.87\%$** | **$[-0.00822, -0.00668]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`Ext_SpotClean_2Step`** | **$-0.00242$** | **$-18.95\%$** | **$[-0.00307, -0.00182]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`M0_Baseline`** | **$-0.00221$** | **$-17.58\%$** | **$[-0.00278, -0.00167]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`M6a_Learned_NoUnmix`** | **$-0.00124$** | **$-10.71\%$** | **$[-0.00133, -0.00117]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`M6b_Learned_GlobalKernel`** | **$-0.00047$** | **$-4.33\%$** | **$[-0.00054, -0.00040]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_Boundary`** | **`M6_Learned_MorphoKernel`** | **`Ext_SpotClean_2Step`** | **$-0.00324$** | **$-23.71\%$** | **$[-0.00380, -0.00267]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_Boundary`** | **`M6_Learned_MorphoKernel`** | **`M0_Baseline`** | **$-0.00428$** | **$-29.11\%$** | **$[-0.00487, -0.00368]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_Boundary`** | **`M6_Learned_MorphoKernel`** | **`M4_Morpho_Bayesian`** | **$-0.00072$** | **$-6.46\%$** | **$[-0.00112, -0.00033]$** | **$9/12$** | **$9.28 \times 10^{-3}$** | **$1.11 \times 10^{-2}$** |
| **`MAE_Boundary`** | **`M6_Learned_MorphoKernel`** | **`M6b_Learned_GlobalKernel`** | **$-0.00084$** | **$-7.43\%$** | **$[-0.00100, -0.00067]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`Ext_SpotClean_2Step`** | **$-0.00565$** | **$-30.48\%$** | **$[-0.00838, -0.00307]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`M0_Baseline`** | **$-0.00520$** | **$-28.75\%$** | **$[-0.00796, -0.00265]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`M4_Morpho_Bayesian`** | **$-0.00232$** | **$-15.24\%$** | **$[-0.00384, -0.00099]$** | **$11/12$** | **$4.88 \times 10^{-3}$** | **$5.99 \times 10^{-3}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`M6b_Learned_GlobalKernel`** | **$-0.00050$** | **$-3.74\%$** | **$[-0.00080, -0.00022]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$7.13 \times 10^{-4}$** |

### 3. Posterior Calibration, Latent Diffusion Recovery & OOD Stress Validation
* **Nominal 90% HPD Coverage** ([`results_360/learned_calibration.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/learned_calibration.csv)):
  * `M6_Learned_MorphoKernel`: **`Coverage_90_All = 0.907`**, **`Coverage_90_Present = 0.888`**, `Mean_CI_Width = 0.045`, $\hat{\lambda} = 67.8\,\mu\text{m}$.
  * `M6b_Learned_GlobalKernel`: `Coverage_90_All = 0.902`, `Coverage_90_Present = 0.885`, `Mean_CI_Width = 0.045`, $\hat{\lambda} = 65.2\,\mu\text{m}$.
  * `M6a_Learned_NoUnmix`: `Coverage_90_All = 0.876`, `Coverage_90_Present = 0.861`, `Mean_CI_Width = 0.043`.
* **Blind Diffusion-Rate Recovery** ([`results_360/learned_beta_recovery.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/learned_beta_recovery.csv)):
  * `Spearman_beta = 0.656` (`5xFAD`), `0.609` (`WT`); `SUB_effect_hat_adj_density = +0.0571` (`5xFAD`, true `+0.0867`) vs. `-0.0005` (`WT`, true `-0.0109`).
* **OOD Robustness Stress Suite** ([`results_stress/ood_stress_metrics.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_stress/ood_stress_metrics.csv)):
  * `M6_Learned_MorphoKernel` achieves the lowest `MAE_27` across all 4 regimes and all 12 models (`Standard_Realistic`: `0.0103`, `Severe_Batch_Shift`: `0.0106` vs. `M4 = 0.0123`, `Ext_SpotClean = 0.0140`, `Ext_NNLS = 0.0236`; `High_Diffusion_1.4x`: `0.0112`; `Missing_Ref_CellType`: `0.0107`) while maintaining 90% HPD coverage between `0.908` and `0.918`.

---

## Part III — Earlier v1–v3.0 Change History

* **v3.0.0**: Eliminated all eval-time heuristics and train/eval physics mismatches in `LearnedBleedModel`, introduced exact Müller (2013) HC1 Bayesian sandwich HPD credible intervals (zero hardcoded multipliers), added 4-regime OOD stress suite, real 10x Visium Space Ranger / AnnData `.h5ad` + H&E vision loaders, modular `src/morpho_deconv/` package & CLI, spatial maps, and automated `pytest` tests.
* **v2**: Removed ground-truth bleed-rate leakage from `M4_Morpho_Bayesian`, isolated `slide.mix_true` exclusively inside `M4_Oracle_Mixing`, introduced `--realism realistic` (platform mismatch, anisotropic exponential lateral diffusion, off-tissue glass spots, nonlinear H&E embeddings, realistic stain-varied H&E patch rendering), and implemented initial two-stage PyTorch deconvolution.
* **v1**: Fixed confounded stratum penalty in `M2_PLIP_Prior`, introduced cytometry-anchored Empirical Bayes ridge calibration, normalized `M3`/`M4` spatial graphs with in-loop simplex-projected Laplacian gradients, and closed the OpenCV H&E nuclear segmentation loop (`synthesize_he_patch` + `segment_patch_nuclei`).
