# Morpho-Bayesian Spatial Transcriptomics Deconvolution (`morpho-deconv` v3.1.0)

**Morphology-guided Variational Empirical Bayes deconvolution with learned, histology-conditioned lateral mRNA diffusion unmixing, sparse/mixed-precision acceleration, external baseline benchmarking, and misspecification-robust Bayesian sandwich uncertainty quantification.**

Designed for spatial transcriptomics (10x Visium + H&E histology) in Alzheimer's disease (`5xFAD` mouse brain) and general tissue architectures, `morpho-deconv` jointly models somatic cell-type abundances, H&E nuclear cytometry and morphology priors, platform reference-to-spatial gene biases, and spatially heterogeneous lateral mRNA bleed-through across anatomical and $\text{A}\beta$ plaque boundaries.

---

## Key Scientific Innovations

1. **Unified Histology-Conditioned Lateral Diffusion Model (`LearnedBleedModel`)**:
   - Models physical mRNA capture at tissue spots and surrounding off-tissue glass capture spots with a **single unified differentiable operator** (strictly identical in training and evaluation, zero post-hoc smoothing or eval-time heuristics):
     $$\tilde{w}_i = (1 - \beta_i) w_i + \beta_i \sum_{j \in \mathcal{N}(i)} K_{ij} w_j$$
     $$\beta_i = \beta_{\max}\,\sigma\!\big(b_0 + s_\beta \tanh(g_\phi(h_i))\big), \qquad K_{ij} = \text{softmax}_{j \in \mathcal{N}(i)}\!\Big(-\frac{d_{ij}}{\lambda} + f_\theta(e_{ij})\Big)$$
   - Directly supervised by the Negative Binomial transcript likelihood on **both tissue spots and peripheral off-tissue glass capture spots** (`capture_all`) with joint ambient background separation (`log_bg`) and gentle pre-activation regularization on $g_\phi(h_i)$ to eliminate saturation artifacts, recovering the true physical diffusion length ($\hat{\lambda} = 67.8\,\mu\text{m}$ vs. true $65.0\,\mu\text{m}$) and elevated `5xFAD` subicular plaque permeability ($+0.057$ vs. WT $-0.001$) blindly from H&E features.
2. **Two-Stage Stop-Gradient Variational Empirical Bayes + Stage-2c Post-Unmixing Calibration**:
   - **Stage 1** learns reference-platform gene efficiency biases $\gamma_g$, per-gene NB dispersion $\alpha_g$, nuclear cytometry variance $\sigma_n$, technical capture-efficiency variance $\sigma_y$, a $3 \times 3$ H&E nuclear segmentation confusion matrix $C$, a nonlinear H&E image prior $\mu_\psi(h_s)$, and a sparse morphology-gated spatial GMRF precision $\sigma_{\text{graph}}$ on training slides.
   - **Stage 2** freezes Stage-1 somatic anchors (`w_somas.detach()`) so diffusion parameters $(\lambda, b_0, s_\beta, g_\phi, f_\theta)$ are identified strictly by cross-boundary and off-tissue NB residuals, followed by **Stage-2c** post-unmixing Empirical Bayes recalibration of $(\sigma_n, \sigma_y)$ with active diffusion $M(\beta, K)$, improving `M6` cell-count accuracy (`MAE_Cells`: $1.37 \to 1.15$, $r_{\text{Cells}}$: $0.966 \to 0.975$) alongside fine-grained composition accuracy (`MAE_27 = 0.0104`).
3. **Misspecification-Robust Bayesian Sandwich Credible Intervals (Zero Hardcoded Multipliers)**:
   - Computes the exact `float64` $(C+1)\times(C+1)$ joint Fisher / Gauss-Newton Hessian over spot log-abundances and technical capture efficiency $(u_s, v_s)$ together with the MacKinnon-White HC1 empirical NB score outer-product meat (Müller 2013, *Biometrika*):
     $$\Sigma_{\text{full}, s}^{\text{sandwich}} = H_{\text{full}, s}^{-1}\big(J_{\text{full}, s}^{\text{NB}} + H_{\text{full}, s}^{\text{prior}}\big) H_{\text{full}, s}^{-1}$$
   - Extracts exact 90% Highest Posterior Density (HPD) intervals on the simplex $[0, 1]$, achieving **90.7% overall / 88.8% present-type empirical coverage** in-distribution and **90.8%–91.8% coverage across all four OOD stress regimes** without any hand-tuned calibration constants.
4. **Speed, Scalability, External Baselines & Real 10x Visium Validation**:
   - Mixed-precision `float32` training/inference (retaining `float64` strictly for $(C+1)\times(C+1)$ sandwich matrix inversion), sparse COO morphology-gated GMRF (`adj_gated`), and `--workers` multi-seed parallelism cut 3-seed LOSO-CV runtime nearly in half (147s for 12 models vs. 280s for 10 models) and deconvolve a full **2,695-spot real 10x Mouse Brain Sagittal Anterior Visium slide in 43 seconds on CPU**.
   - Benchmarks against external methods (`Ext_NNLS` and `Ext_SpotClean_2Step` two-step decontamination $\to$ NB deconvolution) alongside all internal ablations (`M0`–`M6`).
   - Continuous Integration (`.github/workflows/ci.yml`) runs automated `pytest` verification proving bitwise zero-leakage invariance, unified train/eval physics, sparse COO parity, and real Space Ranger / AnnData `.h5ad` ingestion.

---

## Package Structure

```text
morpho-bayesian-deconv/
├── pyproject.toml                   # Package metadata (v3.1.0), CLI entry point (`morpho-deconv`)
├── .github/workflows/ci.yml         # GitHub Actions CI running `pytest -v` on Python 3.11 & 3.12
├── README.md                        # Project overview, methodology, results & usage guide
├── CHANGELOG.md                     # Detailed v1 -> v2 -> v3.0 -> v3.1 scientific audit & redesign log
├── src/morpho_deconv/
│   ├── types.py                     # Taxonomy constants, stratum masks, SpatialSlide dataclass
│   ├── graphs.py                    # Train-only PCA, isotropic/bilateral/discordance spatial graphs
│   ├── vision.py                    # CPU OpenCV H&E morphometry + 64-d texture; optional Cellpose/PLIP hooks
│   ├── simulator.py                 # Realistic (inverse-crime-free) & legacy 5xFAD cohort simulator
│   ├── classical.py                 # External baselines (Ext_NNLS, Ext_SpotClean_2Step) + M0–M5 suite
│   ├── learned.py                   # Unified float32/sparse PyTorch Variational EB + float64 HC1 Sandwich
│   ├── io.py                        # 10x Space Ranger, AnnData (.h5ad), and scRNA-seq reference loaders
│   ├── metrics.py                   # Deconvolution metrics, calibration, beta recovery & slide-level tests
│   ├── plotting.py                  # Summary, calibration, spatial slide maps & OOD stress figures
│   ├── stress.py                    # 4-regime out-of-distribution robustness stress suite
│   ├── benchmark.py                 # Multi-seed (--workers parallel) 4-fold LOSO-CV benchmark orchestrator
│   └── cli.py                       # `morpho-deconv` CLI (`benchmark`, `stress`, `run-visium`)
├── scripts/
│   └── fetch_visium_mouse_brain.py  # Public 10x Mouse Brain Visium download & full-slide empirical demo
├── tests/
│   ├── test_scientific_validity.py  # Zero-leakage (incl. external baselines), unified physics, COO & determinism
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

### Run the 3-Seed $\times$ 4-Fold LOSO-CV Publication Benchmark (Parallel Across Seeds)
```bash
morpho-deconv benchmark --seeds 42 43 44 --realism realistic --workers 3 --output-dir ./results_360
# Equivalent legacy command:
python morpho_bayesian_deconv.py --seeds 42 43 44 --realism realistic --workers 3 --output-dir ./results_360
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

# Or fetch & run the full-slide public 10x Mouse Brain Sagittal Anterior demo (2,695 spots, ~43s CPU)
python scripts/fetch_visium_mouse_brain.py --max-spots 0 --output-dir ./results_visium_demo
```

---

## Verified Publication Benchmark Results (v3.1.0)

### 1. Multi-Seed LOSO-CV Benchmark (3 Seeds $\times$ 4 Slides = 12 Held-Out Folds, 12 Models, Realistic Mode)
From [`results_360/loso_cv_slide_metrics.csv`](results_360/loso_cv_slide_metrics.csv) and [`results_360/slide_level_tests.csv`](results_360/slide_level_tests.csv):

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

* **Slide-Level Paired Tests ($n = 12$ folds)**:
  * `M6` vs. `Ext_NNLS`: **$-41.87\%$ `MAE_27`**, **$-49.70\%$ `MAE_Boundary`**, **$-51.58\%$ `MAE_DAM`** ($12/12$ wins, exact Wilcoxon $p = 4.88 \times 10^{-4}$, $q_{\text{FDR}} = 7.13 \times 10^{-4}$).
  * `M6` vs. `Ext_SpotClean_2Step`: **$-18.95\%$ `MAE_27`**, **$-23.71\%$ `MAE_Boundary`**, **$-30.48\%$ `MAE_DAM`** ($12/12$ wins, $p = 4.88 \times 10^{-4}$, $q_{\text{FDR}} = 7.13 \times 10^{-4}$). Note that two-step constant decontamination (`Ext_SpotClean_2Step`) improves boundaries over `M0` ($0.0137$ vs. $0.0147$) at the cost of interior noise amplification ($0.0121$ vs. $0.0109$), demonstrating why joint histology-conditioned unmixing (`M6`) is essential.
  * `M6` vs. `M0`: **$-17.58\%$ `MAE_27`**, **$-29.11\%$ `MAE_Boundary`**, **$-28.75\%$ `MAE_DAM`** ($12/12$ wins, $p = 4.88 \times 10^{-4}$, $q_{\text{FDR}} = 7.13 \times 10^{-4}$).
  * `M6` vs. `M6b` (constant global bleed): **$-4.33\%$ `MAE_27`**, **$-7.43\%$ `MAE_Boundary`**, **$-3.74\%$ `MAE_DAM`** ($12/12$ wins on all three metrics, $p = 4.88 \times 10^{-4}$).
  * `M6` vs. `M4_Morpho_Bayesian`: **$-6.46\%$ `MAE_Boundary`** ($9/12$ wins, $p = 9.28 \times 10^{-3}$), **$-15.24\%$ `MAE_DAM`** ($11/12$ wins, $p = 4.88 \times 10^{-3}$, $q_{\text{FDR}} = 5.99 \times 10^{-3}$).
* **Exact Müller (2013) HC1 Sandwich 90% HPD Coverage**: `M6_Learned_MorphoKernel` achieves **`0.907`** overall coverage and **`0.888`** on present types (`Mean_CI_Width = 0.045`).

### 2. Out-of-Distribution (OOD) Robustness Stress Suite (4-Fold LOSO-CV)
From [`results_stress/ood_stress_metrics.csv`](results_stress/ood_stress_metrics.csv) and [`results_stress/ood_stress_calibration.csv`](results_stress/ood_stress_calibration.csv):

| OOD Stress Regime | `Ext_NNLS` | `Ext_SpotClean` | `M0_Baseline` | `M4_Morpho` | `M6b_Global` | **`M6_MorphoKernel`** | **`M6` 90% HPD Cov.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Standard_Realistic`** | 0.0193 | 0.0128 | 0.0126 | 0.0108 | 0.0109 | **0.0103** | **0.918 (0.888)** |
| **`Severe_Batch_Shift`** *(2.2x H&E + 1.5x platform)* | 0.0236 | 0.0140 | 0.0138 | 0.0123 | 0.0111 | **0.0106** *(−13.8% vs. M4)* | **0.908 (0.885)** |
| **`High_Diffusion_1.4x`** *(1.4x bleed rate)* | 0.0205 | 0.0144 | 0.0140 | 0.0117 | 0.0119 | **0.0112** | **0.913 (0.875)** |
| **`Missing_Ref_CellType`** *(omits `Astro_Reactive_Gfap`)* | 0.0202 | 0.0132 | 0.0130 | 0.0113 | 0.0114 | **0.0107** | **0.916 (0.882)** |

### 3. Real 10x Genomics Mouse Brain Visium Empirical Demonstration (`V1_Mouse_Brain_Sagittal_Anterior`)
From [`results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_deconvolution.csv`](results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_deconvolution.csv) and [`results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png`](results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png):
* **Full-slide throughput**: 2,695 tissue spots $\times$ 60 curated canonical lineage marker genes across 7 brain lineages processed end-to-end (including OpenCV H&E nuclear morphometry + 64-d patch texture extraction and Müller HC1 sandwich intervals) in **43.3s on CPU**.
* **Anatomical fidelity**: Unsupervised spatial deconvolution sharply delineates the cerebral cortex laminar ribbon (`Ctx_Excitatory`: mean `22.1%`, peak `93.8%`), corpus callosum / anterior commissure / striatal white matter tracts (`Oligodendrocyte`: mean `18.6%`, peak `97.1%`), and pial meningeal rims (`Vascular`: mean `15.9%`, peak `85.5%`).
* **Physically coherent learned lateral diffusion**: Learned spot bleed rates (`beta_hat`: mean `0.0566`, range `0.0253`–`0.1525`) are enriched **1.36×** along low-density tissue edges and ventricular clefts (bottom 15% H&E nuclear density `n_tilde <= 2.81`: `0.0742` vs. dense parenchyma top 50%: `0.0547`) and negatively correlated with total spot UMI (`Spearman ρ = −0.104`, $p = 5.80 \times 10^{-8}$).
