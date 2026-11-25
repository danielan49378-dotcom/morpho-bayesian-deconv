# morpho-deconv

Spatial transcriptomics cell-type deconvolution (`10x Visium + H&E`) with histology-conditioned lateral mRNA diffusion unmixing and Müller (2013) HC1 Bayesian sandwich credible intervals.

![Architecture](docs/architecture_schematic.png)

## Model

For tissue spots $i \in \{1,\dots,S\}$ and peripheral off-tissue glass spots $k \in \{S+1,\dots,N\}$ with scRNA-seq reference $R_{\text{obs}} \in \mathbb{R}_+^{C \times G}$:

$$\tilde{w}_i = (1 - \beta_i) w_i + \beta_i \sum_{j \in \mathcal{N}(i)} K_{ij} w_j, \qquad X_{ig} \sim \text{NegBin}\!\big(y_i ((\tilde{W} R_{\text{eff}})_{ig} + b_g),\; \alpha_g\big)$$

$$\beta_i = \beta_{\max}\,\sigma\!\big(b_0 + s_\beta \tanh(g_\phi(h_i))\big), \qquad K_{ij} = \text{softmax}_{j \in \mathcal{N}(i)}\!\Big(-\frac{d_{ij}}{\lambda} + f_\theta(e_{ij})\Big)$$

- **Stage 1** fits shared platform gene biases $\gamma_g$, per-gene NB dispersion $\alpha_g$, cytometry/capture noise $(\sigma_n, \sigma_y)$, a $3 \times 3$ nuclear stratum confusion matrix $C$, an H&E prior MLP $\mu_\psi(h_s)$, and sparse COO bilateral GMRF smoothness $\sigma_{\text{graph}}$.
- **Stage 2** freezes Stage-1 somatic anchors and trains $(\lambda, b_0, s_\beta, g_\phi, f_\theta)$ on the combined tissue + off-tissue glass NB likelihood, then recalibrates $(\sigma_n, \sigma_y)$ with active diffusion (Step 2c).
- **Uncertainty**: `float64` $(C+1)\times(C+1)$ Fisher / Gauss-Newton Hessian over $(u_s, v_s)$ with MacKinnon-White HC1 empirical per-gene NB score outer products, yielding 90% HPD simplex intervals without hardcoded scaling multipliers.

## Install & Usage

```bash
pip install -e ".[dev]"
pytest -v

# 3-seed x 4-fold LOSO-CV benchmark (12 models) -> ./results
morpho-deconv benchmark --seeds 42 43 44 --workers 3 --output-dir ./results

# 4-regime OOD perturbation stress suite -> ./results_stress
morpho-deconv stress --seed 42 --output-dir ./results_stress

# Real 10x Space Ranger Mouse Brain Visium + Allen/BICCN snRNA-seq validation (2,695 tissue + 591 glass spots)
python scripts/fetch_visium_mouse_brain.py --output-dir ./results_visium_demo

# Run on your own 10x Space Ranger outs/ directory or .h5ad + scRNA-seq reference
morpho-deconv run-visium --input <outs_or_h5ad> --reference <ref.h5ad> --output-dir ./results_visium
```

## Real 10x Visium + Allen/BICCN snRNA-seq Validation

Running [`scripts/fetch_visium_mouse_brain.py`](scripts/fetch_visium_mouse_brain.py) on real 10x Space Ranger `V1_Mouse_Brain_Sagittal_Anterior` (**2,695 tissue spots + 591 real peripheral off-tissue glass spots** + hires H&E) with the **Allen/BICCN Mouse Motor Cortex snRNA-seq atlas** (26,431 nuclei, 18 subclasses, 342 aligned markers; Yao et al., *Nature* 2021) finishes in **34.6s on CPU**:

![Real 10x Visium + Allen snRNA-seq](results_visium_demo/V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png)

- **Cortical laminar cascade (unsupervised)**: `L2/3 IT` $\to$ `L5 IT` $\to$ `L6 CT` $\to$ `Oligo` (corpus callosum) plus 1-spot-wide pial meninges (`VLMC` + `Endo` + `Peri`).
- **Glass-supervised physical diffusion**: $\hat{\lambda} = 70.0\,\mu\text{m}$, with $\hat{\beta}$ enriched **1.38×** at low-density tissue margins/clefts (`0.233` vs. `0.169` in dense parenchyma).
- **OOD-aware HC1 uncertainty**: 90% CI width is tighter in reference-matched cortex/white matter (`0.117`) and automatically widens in unmodeled olfactory/subcortical regions (`0.124`).
- **80/20 held-out gene benchmark (70 unseen genes, [`real_visium_heldout_gene_benchmark.csv`](results_visium_demo/real_visium_heldout_gene_benchmark.csv))**: `M6` median per-gene Pearson $r = 0.1825$ (**+22.8%** vs. `Ext_NNLS` `0.1486`, **+8.8%** vs. `Ext_SpotClean_2Step` `0.1678`).

## Simulation LOSO-CV & OOD Stress Benchmarks

**3-seed $\times$ 4-fold LOSO-CV** ($n = 12$ held-out slide folds, [`results/loso_cv_slide_metrics.csv`](results/loso_cv_slide_metrics.csv), [`results/slide_level_tests.csv`](results/slide_level_tests.csv)):

| Model | `MAE_27` | `JSD_27` | `MAE_9` | `MAE_Cells` | `MAE_Boundary` | `MAE_Interior` | `MAE_DAM` | `r_PIG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ext_NNLS` | 0.0179 | 0.0799 | 0.0403 | 5.9989 | 0.0207 | 0.0156 | 0.0370 | 0.4492 |
| `Ext_SpotClean_2Step` | 0.0130 | 0.0473 | 0.0268 | 4.3714 | 0.0140 | 0.0122 | 0.0199 | 0.6183 |
| `M0_Baseline` | 0.0127 | 0.0464 | 0.0273 | 4.2641 | 0.0151 | 0.0109 | 0.0193 | 0.6241 |
| `M4_Morpho_Bayesian` | 0.0110 | 0.0349 | 0.0224 | **1.0273** | 0.0115 | 0.0105 | 0.0184 | 0.6056 |
| `M5_Permuted_Control` | 0.0147 | 0.0600 | 0.0348 | 6.3002 | 0.0176 | 0.0125 | 0.0261 | 0.4880 |
| `M6a_Learned_NoUnmix` | 0.0117 | 0.0384 | 0.0266 | 1.1251 | 0.0137 | **0.0100** | 0.0141 | 0.7109 |
| `M6b_Learned_GlobalKernel` | 0.0109 | 0.0314 | 0.0233 | 1.1674 | 0.0113 | 0.0106 | 0.0137 | **0.7243** |
| **`M6_Learned_MorphoKernel`** | **0.0104** | **0.0283** | **0.0221** | 1.1633 | **0.0105** | 0.0104 | **0.0131** | 0.7239 |

- **Paired slide-level tests ($n=12$)**: `M6` beats `M0` (−18.1% `MAE_27`, −30.3% `MAE_Boundary`, −32.0% `MAE_DAM`), `Ext_NNLS` (−41.6%), `Ext_SpotClean_2Step` (−19.4%), and `M6b` (−4.1%) on 12/12 folds ($p = 4.88 \times 10^{-4}$), and beats `M4` on `MAE_27` (−4.7%, $p = 0.0068$), `MAE_Boundary` (−8.8%, $p = 9.8 \times 10^{-4}$), and `MAE_DAM` (−28.6%, 12/12 wins).
- **Calibration & OOD stress (`results_stress/`)**: 90% HPD coverage is **90.9%** all / **89.0%** present (width `0.045`); `M6` wins all 4 OOD regimes (`Standard`: `0.0104`, `Severe_Batch_Shift`: `0.0108` vs. `M4` `0.0127`, `High_Diffusion_1.4x`: `0.0113`, `Missing_Ref_CellType`: `0.0109`) with 90.9%–92.3% coverage.

![Diagnostics](results/learned_model_diagnostics.png)
![Spatial Maps](results/spatial_slide_maps.png)

## Scope & Limitations

- **Ground-truth evaluation**: Exact cell-proportion MAE and HPD coverage metrics come from [`src/morpho_deconv/simulator.py`](src/morpho_deconv/simulator.py). The real 10x Visium validation uses real Space Ranger glass spots and real Allen/BICCN cortical snRNA-seq profiles, verified via cortical laminar anatomy and 80/20 held-out gene prediction, without orthogonal single-cell spatial ground truth (e.g., MERFISH/Xenium).
- **Vision backend**: H&E nuclear cytometry and 64-d patch textures use CPU OpenCV (`OpenCVVisionExtractor`); external embeddings or nuclear counts can be passed via AnnData `.obs`/`.obsm`.
- **External baselines**: `Ext_NNLS` and `Ext_SpotClean_2Step` are leak-free Python implementations inside the same evaluation harness rather than native R/GPU installations of SpotClean, RCTD, or cell2location.

## License

[MIT](LICENSE)
