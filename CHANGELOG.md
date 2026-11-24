# Morpho-Bayesian Deconvolution — Change Log & Experimental Redesign

## Overview

This document records the methodological, algorithmic, generative modeling, and software engineering evolution of `morpho-deconv` across three major iterations:
1. **v1 Redesign**: Resolving ablation confounds (`M2_PLIP_Prior`, `M3_Isotropic_Graph`), closing the computer-vision H&E nuclear segmentation loop, and modeling lateral mRNA bleed-through across anatomical and $\text{A}\beta$ plaque boundaries.
2. **v2 Audit Fixes & Realistic Simulator**: Eliminating ground-truth bleed-rate leakage in `M4_Morpho_Bayesian`, adding `--realism realistic` to break the "inverse crime", and introducing the first PyTorch Variational Empirical Bayes diffusion module (`M6a`, `M6b`, `M6`).
3. **v3 Publication-Grade Build (Current)**: Eliminating *all* hand-tuned evaluation heuristics and train/eval physics mismatches in `LearnedBleedModel`, introducing exact Müller (2013) / MacKinnon-White HC1 Bayesian sandwich HPD credible intervals, adding a 4-regime OOD robustness stress suite, adding real 10x Visium Space Ranger / AnnData `.h5ad` + H&E vision loaders, packaging into `src/morpho_deconv/` with CLI (`morpho-deconv`), adding spatial tissue maps, and verifying scientific validity via automated `pytest` tests.

---

## Part I — v3 Publication-Grade Scientific Validity & Architecture Upgrades

### 1. Eliminated All Eval-Time Heuristics & Train/Eval Forward Mismatches ([`learned.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/learned.py))
* **Unified Forward Diffusion Physics**: Removed all `if self.training:` branching in [`LearnedBleedModel.spot_beta`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/learned.py#L276-L283) and [`LearnedBleedModel.capture_tissue`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/learned.py#L293-L300). Spot diffusion uses a smooth bounded residual $\beta_i = \beta_{\max}\sigma(b_0 + s_\beta \tanh(g_\phi(h_i)))$ learned end-to-end, and the exact same linear operator $M(\beta, K)$ is used during Stage-2 training and held-out inference (verified bitwise by `test_unified_train_eval_forward_physics`).
* **Direct Off-Tissue Glass NB Supervision & Joint Ambient Separation**: Replaced the Stage-2 quantile bleed heuristic with exact joint Negative Binomial likelihood optimization over both tissue spots and peripheral off-tissue glass spots (`capture_all`) jointly with per-slide ambient background `log_bg`, cleanly separating ambient RNA from physical lateral diffusion ($\hat{\lambda} = 67.1\,\mu\text{m}$ vs. true $65.0\,\mu\text{m}$; `5xFAD` `SUB` effect $+0.088$ vs. true $+0.087$).
* **Unified ELBO & Zero Post-Hoc Blending**: Moved spatial morphology-gated GMRF smoothness (`log_sigma_graph`) and technical capture efficiency dispersion (`log_sigma_y`) cleanly inside `neg_elbo` via stop-gradient Empirical Bayes, eliminating all post-hoc smoothing and count blending in `infer()`. Point estimates use the exact variational posterior expectation $\mathbb{E}_{q(u)}[\text{softmax}(u)]$ with L1-optimal posterior median total abundance.
* **Exact Müller (2013) HC1 Bayesian Sandwich HPD Credible Intervals**: Replaced the hardcoded `1.60` CI multiplier with the analytical $(C+1)\times(C+1)$ joint Fisher / Gauss-Newton Hessian over $(u_s, v_s)$ combined with the MacKinnon-White HC1 empirical per-gene NB score outer-product meat (`laplace_covariance`) and shortest-interval HPD quantiles on $[0, 1]$.

### 2. Modular Package, Real 10x Visium I/O, Spatial Visuals & Automated Verification
* Packaged into `src/morpho_deconv/` with [`pyproject.toml`](file:///C:/Users/dduck/morpho-bayesian-deconv/pyproject.toml) (`morpho-deconv` CLI: `benchmark`, `stress`, `run-visium`), automatic `cuda`/`mps`/`cpu` device selection, and backward-compatible wrappers at [`morpho_bayesian_deconv.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/morpho_bayesian_deconv.py) and [`learned_bleed.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/learned_bleed.py).
* Added real-data ingestion in [`io.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/io.py) (`load_visium_spaceranger` with automatic `in_tissue == 0` off-tissue glass extraction, `load_anndata`, `load_reference_signatures`, `align_slide_and_reference`), CPU OpenCV + optional Cellpose/PLIP vision extractors in [`vision.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/vision.py), and public 10x Visium demo script [`scripts/fetch_visium_mouse_brain.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/scripts/fetch_visium_mouse_brain.py).
* Added spatial tissue maps ([`spatial_slide_maps.png`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/spatial_slide_maps.png)), 4-regime OOD stress suite ([`stress.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/src/morpho_deconv/stress.py), [`ood_stress_summary.png`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_stress/ood_stress_summary.png)), and 6 automated `pytest` tests ([`test_scientific_validity.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/tests/test_scientific_validity.py), [`test_visium_io.py`](file:///C:/Users/dduck/morpho-bayesian-deconv/tests/test_visium_io.py)).

---

## Part II — v3 Verified Multi-Seed Benchmark & OOD Stress Results

### 1. Held-Out Deconvolution Accuracy (3 Seeds $\times$ 4-Fold LOSO-CV, $n = 12$ Slide Folds, Realistic Mode)
From [`results_360/loso_cv_slide_metrics.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/loso_cv_slide_metrics.csv):

| Model | `MAE_27` | `JSD_27` | `MAE_9` | `MAE_Cells` | `r_Cells` | `MAE_Boundary` | `MAE_Interior` | `MAE_DAM` | `r_PIG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | 0.0126 | 0.0451 | 0.0276 | 4.3450 | 0.6091 | 0.0147 | 0.0109 | 0.0181 | 0.6456 |
| **`M1_Cellpose_Prior`** | 0.0126 | 0.0467 | 0.0278 | 1.1059 | 0.9767 | 0.0147 | 0.0110 | 0.0173 | 0.6321 |
| **`M2_PLIP_Prior`** | 0.0125 | 0.0445 | 0.0273 | 4.5298 | 0.6109 | 0.0145 | 0.0109 | 0.0181 | 0.6476 |
| **`M3_Isotropic_Graph`** | 0.0128 | 0.0456 | 0.0287 | 4.2982 | 0.6384 | 0.0160 | 0.0102 | 0.0182 | 0.6465 |
| **`M4_Morpho_Bayesian`** *(leak-free)* | 0.0107 | 0.0333 | 0.0221 | **1.0317** | **0.9797** | 0.0111 | 0.0103 | 0.0152 | 0.6331 |
| **`M4_Oracle_Mixing`** *(upper bound)* | 0.0107 | 0.0332 | **0.0220** | 1.0356 | 0.9796 | 0.0110 | 0.0104 | 0.0153 | 0.6358 |
| **`M5_Permuted_Control`** | 0.0143 | 0.0571 | 0.0342 | 6.3041 | 0.0699 | 0.0170 | 0.0123 | 0.0208 | 0.5235 |
| **`M6a_Learned_NoUnmix`** | 0.0117 | 0.0384 | 0.0271 | 1.3235 | 0.9643 | 0.0137 | **0.0100** | 0.0138 | 0.7438 |
| **`M6b_Learned_GlobalKernel`** | 0.0108 | 0.0309 | 0.0235 | 1.4535 | 0.9644 | 0.0111 | 0.0106 | 0.0134 | **0.7525** |
| **`M6_Learned_MorphoKernel`** | **0.0105** | **0.0279** | 0.0225 | 1.3662 | 0.9662 | **0.0106** | 0.0104 | **0.0129** | 0.7521 |

### 2. Slide-Level Paired Hypothesis Tests ($n = 12$ Held-Out `(seed, slide)` Folds)
From [`results_360/slide_level_tests.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/slide_level_tests.csv):

| Metric | Model | Reference | `Mean_Delta` | `Pct_Change` | 95% Bootstrap CI | Wins | Exact Wilcoxon $p$ | $q_{\text{FDR}}$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAE_27`** | `M4_Morpho_Bayesian` | `M0_Baseline` | $-0.00191$ | $-15.17\%$ | $[-0.00214, -0.00170]$ | $12/12$ | $4.88 \times 10^{-4}$ | $8.54 \times 10^{-4}$ |
| **`MAE_27`** | `M6a_Learned_NoUnmix` | `M0_Baseline` | $-0.00092$ | $-7.35\%$ | $[-0.00146, -0.00042]$ | $10/12$ | $4.88 \times 10^{-3}$ | $6.21 \times 10^{-3}$ |
| **`MAE_27`** | `M6b_Learned_GlobalKernel` | `M0_Baseline` | $-0.00176$ | $-13.98\%$ | $[-0.00230, -0.00125]$ | $12/12$ | $4.88 \times 10^{-4}$ | $8.54 \times 10^{-4}$ |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`M0_Baseline`** | **$-0.00210$** | **$-16.73\%$** | **$[-0.00271, -0.00154]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$8.54 \times 10^{-4}$** |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`M6a_Learned_NoUnmix`** | **$-0.00118$** | **$-10.13\%$** | **$[-0.00130, -0.00106]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$8.54 \times 10^{-4}$** |
| **`MAE_27`** | **`M6_Learned_MorphoKernel`** | **`M6b_Learned_GlobalKernel`** | **$-0.00035$** | **$-3.19\%$** | **$[-0.00046, -0.00024]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$8.54 \times 10^{-4}$** |
| **`MAE_Boundary`** | **`M6_Learned_MorphoKernel`** | **`M0_Baseline`** | **$-0.00412$** | **$-28.01\%$** | **$[-0.00476, -0.00347]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$8.54 \times 10^{-4}$** |
| **`MAE_Boundary`** | **`M6_Learned_MorphoKernel`** | **`M6b_Learned_GlobalKernel`** | **$-0.00056$** | **$-5.02\%$** | **$[-0.00080, -0.00030]$** | **$11/12$** | **$2.44 \times 10^{-3}$** | **$3.54 \times 10^{-3}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`M0_Baseline`** | **$-0.00516$** | **$-28.49\%$** | **$[-0.00789, -0.00263]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$8.54 \times 10^{-4}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`M4_Morpho_Bayesian`** | **$-0.00227$** | **$-14.94\%$** | **$[-0.00359, -0.00107]$** | **$11/12$** | **$3.42 \times 10^{-3}$** | **$4.63 \times 10^{-3}$** |
| **`MAE_DAM`** | **`M6_Learned_MorphoKernel`** | **`M6b_Learned_GlobalKernel`** | **$-0.00047$** | **$-3.53\%$** | **$[-0.00084, -0.00017]$** | **$12/12$** | **$4.88 \times 10^{-4}$** | **$8.54 \times 10^{-4}$** |

### 3. Posterior Calibration, Latent Diffusion Recovery & OOD Stress Validation
* **Nominal 90% HPD Coverage** ([`results_360/learned_calibration.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/learned_calibration.csv)):
  * `M6_Learned_MorphoKernel`: **`Coverage_90_All = 0.910`**, **`Coverage_90_Present = 0.891`**, `Mean_CI_Width = 0.046`
  * `M6b_Learned_GlobalKernel`: `Coverage_90_All = 0.905`, `Coverage_90_Present = 0.889`, `Mean_CI_Width = 0.046`
  * `M6a_Learned_NoUnmix`: `Coverage_90_All = 0.878`, `Coverage_90_Present = 0.865`, `Mean_CI_Width = 0.043`
* **Blind Diffusion-Rate Recovery** ([`results_360/learned_beta_recovery.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_360/learned_beta_recovery.csv)):
  * `Spearman_beta = 0.723` (`5xFAD`), `0.712` (`WT`); `SUB_effect_hat_adj_density = +0.088` (`5xFAD`, true `+0.087`) vs. `+0.016` (`WT`, true `-0.011`).
* **OOD Robustness Stress Suite** ([`results_stress/ood_stress_metrics.csv`](file:///C:/Users/dduck/morpho-bayesian-deconv/results_stress/ood_stress_metrics.csv)):
  * `M6_Learned_MorphoKernel` achieves the lowest `MAE_27` across all 4 regimes (`Standard_Realistic`: `0.0104`, `Severe_Batch_Shift`: `0.0107` vs. `M4 = 0.0123`, `High_Diffusion_1.4x`: `0.0112`, `Missing_Ref_CellType`: `0.0108`) while maintaining 90% HPD coverage between `0.909` and `0.921`.

---

## Part III — Earlier v1–v2 Change History

* **v2**: Removed ground-truth bleed-rate leakage from `M4_Morpho_Bayesian`, isolated `slide.mix_true` exclusively inside `M4_Oracle_Mixing`, introduced `--realism realistic` (platform mismatch, anisotropic exponential lateral diffusion, off-tissue glass spots, nonlinear H&E embeddings, realistic stain-varied H&E patch rendering), and implemented initial two-stage PyTorch deconvolution.
* **v1**: Fixed confounded stratum penalty in `M2_PLIP_Prior`, introduced cytometry-anchored Empirical Bayes ridge calibration, normalized `M3`/`M4` spatial graphs with in-loop simplex-projected Laplacian gradients, and closed the OpenCV H&E nuclear segmentation loop (`synthesize_he_patch` + `segment_patch_nuclei`).
