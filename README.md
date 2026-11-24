# Morpho-Bayesian Spatial Transcriptomics Deconvolution (`morpho-deconv`)

**Morphology-guided Variational Empirical Bayes deconvolution with learned, histology-conditioned lateral mRNA diffusion unmixing and misspecification-robust Bayesian sandwich uncertainty quantification.**

Designed for spatial transcriptomics (10x Visium + H&E histology) in Alzheimer's disease (`5xFAD` mouse brain) and general tissue architectures, `morpho-deconv` jointly models somatic cell-type abundances, H&E nuclear cytometry and morphology priors, platform reference-to-spatial gene biases, and spatially heterogeneous lateral mRNA bleed-through across anatomical and $\text{A}\beta$ plaque boundaries.

---

## Key Scientific Innovations

1. **Unified Histology-Conditioned Lateral Diffusion Model (`LearnedBleedModel`)**:
   - Models physical mRNA capture at tissue spots and surrounding off-tissue glass capture spots with a **single unified differentiable operator** (strictly identical in training and evaluation, zero post-hoc smoothing or eval-time heuristics):
     $$\tilde{w}_i = (1 - \beta_i) w_i + \beta_i \sum_{j \in \mathcal{N}(i)} K_{ij} w_j$$
     $$\beta_i = \beta_{\max}\,\sigma\!\big(b_0 + s_\beta \tanh(g_\phi(h_i))\big), \qquad K_{ij} = \text{softmax}_{j \in \mathcal{N}(i)}\!\Big(-\frac{d_{ij}}{\lambda} + f_\theta(e_{ij})\Big)$$
   - Directly supervised by the Negative Binomial transcript likelihood on **both tissue spots and peripheral off-tissue glass capture spots** (`capture_all`) with joint ambient background separation (`log_bg`), recovering the true physical diffusion length ($\hat{\lambda} = 67.1\,\mu\text{m}$ vs. true $65.0\,\mu\text{m}$) and elevated `5xFAD` subicular plaque permeability ($+0.088$ vs. true $+0.087$) blindly from H&E features.
2. **Two-Stage Stop-Gradient Variational Empirical Bayes**:
   - **Stage 1** learns reference-platform gene efficiency biases $\gamma_g$, per-gene NB dispersion $\alpha_g$, nuclear cytometry variance $\sigma_n$, technical capture-efficiency variance $\sigma_y$, a $3 \times 3$ H&E nuclear segmentation confusion matrix $C$, a nonlinear H&E image prior $\mu_\psi(h_s)$, and a morphology-gated spatial GMRF precision $\sigma_{\text{graph}}$ on training slides.
   - **Stage 2** freezes Stage-1 somatic anchors (`w_somas.detach()`) so diffusion parameters $(\lambda, b_0, s_\beta, g_\phi, f_\theta)$ are identified strictly by cross-boundary and off-tissue NB residuals.
3. **Misspecification-Robust Bayesian Sandwich Credible Intervals (Zero Hardcoded Multipliers)**:
   - Computes the exact $(C+1)\times(C+1)$ joint Fisher / Gauss-Newton Hessian over spot log-abundances and technical capture efficiency $(u_s, v_s)$ together with the MacKinnon-White HC1 empirical NB score outer-product meat (Müller 2013, *Biometrika*):
     $$\Sigma_{\text{full}, s}^{\text{sandwich}} = H_{\text{full}, s}^{-1}\big(J_{\text{full}, s}^{\text{NB}} + H_{\text{full}, s}^{\text{prior}}\big) H_{\text{full}, s}^{-1}$$
   - Extracts exact 90% Highest Posterior Density (HPD) intervals on the simplex $[0, 1]$, achieving **91.0% overall / 89.1% present-type empirical coverage** in-distribution and **90.9%–92.1% coverage across all four OOD stress regimes** without any hand-tuned calibration constants.
4. **Zero-Leakage Realistic Benchmark & Real 10x Visium Support**:
   - Verified by automated `pytest` assertions proving bitwise invariance to poisoning all simulator ground-truth fields (`w_true`, `p_true`, `bleed_rate_true`, `mix_true`, `regions`, `is_boundary`, `is_plaque`) for every non-oracle model.
   - Supports real **10x Visium Space Ranger `outs/`** directories (automatically ingesting off-tissue glass spots from `raw_feature_bc_matrix.h5`) and **AnnData `.h5ad`** files with a zero-download CPU OpenCV vision backend and optional Cellpose / PLIP plugin hooks.

---

## Package Structure

```text
morpho-bayesian-deconv/
├── pyproject.toml                   # Package metadata, CLI entry point (`morpho-deconv`), optional extras
├── README.md                        # Project overview, methodology, results & usage guide
├── CHANGELOG.md                     # Detailed v1 -> v2 -> v3 scientific audit & redesign log
├── src/morpho_deconv/
│   ├── types.py                     # Taxonomy constants, stratum masks, SpatialSlide dataclass
│   ├── graphs.py                    # Train-only PCA, isotropic/bilateral/discordance spatial graphs
│   ├── vision.py                    # CPU OpenCV H&E morphometry + 64-d texture; optional Cellpose/PLIP hooks
│   ├── simulator.py                 # Realistic (inverse-crime-free) & legacy 5xFAD cohort simulator
│   ├── classical.py                 # Classical Negative Binomial MAP suite (M0–M5 & M4_Oracle_Mixing)
│   ├── learned.py                   # Unified PyTorch Variational EB + Müller HC1 Sandwich HPD model
│   ├── io.py                        # 10x Space Ranger, AnnData (.h5ad), and scRNA-seq reference loaders
│   ├── metrics.py                   # Deconvolution metrics, calibration, beta recovery & slide-level tests
│   ├── plotting.py                  # Summary, calibration, spatial slide maps & OOD stress figures
│   ├── stress.py                    # 4-regime out-of-distribution robustness stress suite
│   ├── benchmark.py                 # Multi-seed 4-fold LOSO-CV benchmark orchestrator
│   └── cli.py                       # `morpho-deconv` CLI (`benchmark`, `stress`, `run-visium`)
├── scripts/
│   └── fetch_visium_mouse_brain.py  # Public 10x Mouse Brain Visium download & end-to-end demo
├── tests/
│   ├── test_scientific_validity.py  # Zero-leakage, unified physics, conservation & determinism tests
│   └── test_visium_io.py            # Space Ranger & AnnData round-trip I/O + deconvolution tests
├── morpho_bayesian_deconv.py        # Backward-compatible CLI/import wrapper
└── learned_bleed.py                 # Backward-compatible re-export wrapper
```

---

## Installation & Quickstart

```bash
# 1. Editable install (core dependencies)
pip install -e .

# Optional: automated tests & linting
pip install -e ".[dev]"

# Optional: real Cellpose + HuggingFace PLIP vision plugins
pip install -e ".[vision]"

# Optional: scanpy helper for fetching public 10x Visium datasets
pip install -e ".[visium-fetch]"
```

### Run Automated Scientific Verification Tests
```bash
pytest -v
```

### Run the 3-Seed $\times$ 4-Fold LOSO-CV Publication Benchmark
```bash
morpho-deconv benchmark --seeds 42 43 44 --realism realistic --output-dir ./results_360
# Equivalent legacy command:
python morpho_bayesian_deconv.py --seeds 42 43 44 --realism realistic --output-dir ./results_360
```

### Run the 4-Regime Out-of-Distribution (OOD) Robustness Stress Suite
```bash
morpho-deconv stress --seed 42 --output-dir ./results_stress
```

### Run on Real 10x Visium Data (Space Ranger `outs/` or `.h5ad`)
```bash
# Run on your own Space Ranger directory or AnnData .h5ad + scRNA-seq reference
morpho-deconv run-visium \
  --input /path/to/spaceranger/outs \
  --reference /path/to/scrna_reference.h5ad \
  --cell-type-col cell_type \
  --output-dir ./results_visium

# Or fetch & run the public 10x Mouse Brain Sagittal Anterior demo
python scripts/fetch_visium_mouse_brain.py --output-dir ./results_visium_demo
```

---

## Verified Publication Benchmark Results

### 1. Multi-Seed LOSO-CV Benchmark (3 Seeds $\times$ 4 Slides = 12 Held-Out Folds, Realistic Mode)
From [`results_360/loso_cv_slide_metrics.csv`](results_360/loso_cv_slide_metrics.csv) and [`results_360/slide_level_tests.csv`](results_360/slide_level_tests.csv):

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

* **Slide-Level Paired Tests ($n = 12$ folds)**:
  * `M6` vs. `M0`: **$-16.73\%$ `MAE_27`** ($12/12$ wins, exact Wilcoxon $p = 4.88 \times 10^{-4}$, $q_{\text{FDR}} = 8.54 \times 10^{-4}$), **$-28.01\%$ `MAE_Boundary`** ($12/12$ wins), **$-28.49\%$ `MAE_DAM`** ($12/12$ wins).
  * `M6` vs. `M6b` (constant global bleed): **$-3.19\%$ `MAE_27`** ($12/12$ wins, $p = 4.88 \times 10^{-4}$), **$-5.02\%$ `MAE_Boundary`** ($11/12$ wins, $p = 0.00244$), **$-3.53\%$ `MAE_DAM`** ($12/12$ wins).
  * `M6` vs. `M4_Morpho_Bayesian`: **$-14.94\%$ `MAE_DAM`** ($11/12$ wins, $p = 0.00342$, $q_{\text{FDR}} = 0.00463$).
* **Exact Müller (2013) HC1 Sandwich 90% HPD Coverage**: `M6_Learned_MorphoKernel` achieves **`0.910`** overall coverage and **`0.891`** on present types (`Mean_CI_Width = 0.046`).

### 2. Out-of-Distribution (OOD) Robustness Stress Suite (4-Fold LOSO-CV)
From [`results_stress/ood_stress_metrics.csv`](results_stress/ood_stress_metrics.csv) and [`results_stress/ood_stress_calibration.csv`](results_stress/ood_stress_calibration.csv):

| OOD Stress Regime | `M0_Baseline` `MAE_27` | `M4_Morpho_Bayesian` `MAE_27` | `M6a_NoUnmix` `MAE_27` | `M6b_GlobalKernel` `MAE_27` | **`M6_MorphoKernel` `MAE_27`** | **`M6` 90% HPD Coverage** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Standard_Realistic`** | 0.0126 | 0.0108 | 0.0116 | 0.0109 | **0.0104** | **0.921** |
| **`Severe_Batch_Shift`** *(2.2x H&E + 1.5x platform)* | 0.0138 | 0.0123 | 0.0119 | 0.0111 | **0.0107** *(−13.0% vs. M4)* | **0.909** |
| **`High_Diffusion_1.4x`** *(1.4x bleed rate)* | 0.0140 | 0.0117 | 0.0131 | 0.0119 | **0.0112** | **0.919** |
| **`Missing_Ref_CellType`** *(omits `Astro_Reactive_Gfap`)* | 0.0130 | 0.0113 | 0.0121 | 0.0113 | **0.0108** | **0.917** |
