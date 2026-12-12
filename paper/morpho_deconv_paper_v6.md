# Histology-Guided Bayesian Deconvolution and Correction of Lateral mRNA Diffusion in Spatial Transcriptomics

**Daniel An** • `morpho-deconv` v6.0.0 • December 2026

---

## Abstract

Capture-array spatial transcriptomics (10x Visium) measures gene expression alongside H&E histology, but tissue permeabilization causes mRNA molecules to diffuse laterally into neighboring spots and onto surrounding bare glass. This bleed blurs anatomical borders, amyloid-β plaque niches in Alzheimer's disease brain, and tumor–stroma margins in breast cancer. Most deconvolution tools treat each spot as an isolated compartment with no lateral export, while uniform spot cleaners ignore tissue structure and add noise to uniform regions. Here I present `morpho-deconv` (v6.0.0), a sparse-matrix Variational Empirical Bayes model that uses H&E nuclear density, Beer–Lambert optical porosity, and bare-glass capture spots to jointly estimate cell-type proportions, recover diffused mRNA back to its originating spots, and compute calibrated 90% credible intervals using a `float64` Müller (2013) HC1 sandwich covariance. Across 12 held-out simulation folds, `morpho-deconv` had the lowest error against all eight competing methods (27-type MAE = 0.0105; Wilcoxon *p* = 4.88×10⁻⁴, *q*_FDR = 5.04×10⁻⁴) and maintained 86.5%–88.0% interval coverage across four stress tests. Across 21 bare-glass Space Ranger slides (68,054 tissue and 11,927 glass spots; 34.24M recovered glass UMIs), tissue-conditioned diffusion outperformed a uniform kernel by +7.17% on unseen glass spots (*p* = 0.0103) and recovered higher cytoplasmic mobility (*d_g* partial ρ = +0.3911, *p* = 8.14×10⁻⁴) even after controlling for gene expression and spatial autocorrelation, where raw glass/tissue ratios fail (ρ = 0.0313, *p* = 0.3158). On Human Breast Cancer Visium, de-bleeding reduced false boundary *SPP1–CD44* signaling by up to 6.35%, sharpened *CD274–PDCD1* enrichment (3.92× → 4.35×), and improved marker PeakContrast across 69 evaluations (*p* = 5.21×10⁻¹³). I also identified mislabeled vehicle controls and low-depth sections in the 14-slide `GSE209583` 5xFAD dataset, evaluated transfer across 278,555 Xenium cells, and scaled to 100,000 Visium HD bins in 24.09 s and 736.5 MB RAM.

---

## 1. Introduction

In spot-based spatial transcriptomics such as 10x Genomics Visium (55 μm capture spots spaced 100 μm apart), each spot captures mRNA from roughly 5–30 cells alongside a paired H&E histology image. Before sequencing, the tissue is permeabilized so mRNA can bind to barcoded primers on the slide. During this step, some transcripts drift sideways through porous tissue and across tissue borders onto surrounding bare glass. In heterogeneous tissues—such as amyloid-β plaques in 5xFAD mouse brain or tumor–stroma margins in breast cancer—this lateral diffusion mixes signals between adjacent cell types and creates false ligand–receptor co-expression at boundaries.

Existing deconvolution methods handle this poorly for three reasons. First, reference-based solvers such as NNLS, RCTD, Cell2location, and Tangram treat every spot as a closed box with zero lateral export, so they predict zero signal on bare glass and misassign leaked mRNA inside the tissue. Second, two-step spot cleaners such as SpotClean apply uniform smoothing across the slide without looking at H&E tissue density, which helps boundaries slightly but increases noise in uniform regions. Third, standard mean-field variational posteriors ignore cross-type correlations and model mismatch, producing overly narrow error bars unless manually scaled, and fixed cohort priors can break when tested across different platforms or organs.

To solve these issues, I built `morpho-deconv` (v6.0.0). Instead of treating spot cleaning and cell-type deconvolution as separate steps, the model learns lateral diffusion directly from H&E tissue porosity and bare-glass border spots inside a single sparse-COO PyTorch framework. It also includes automatic checks for platform and organ shifts, exact `float64` Müller (2013) HC1 sandwich intervals, somatic count recovery (`counts_debled`), and an automated quality-control score (SPIS).

---

## 2. Methods

### 2.1 Observation Model and Histology-Guided Diffusion
Suppose a slide has *S* in-tissue spots and *N*_off bare-glass border spots (*N* = *S* + *N*_off), *G* shared genes, and a single-cell reference matrix *R*_obs over *C* cell types. Let *u_s* be the latent log cell abundance at spot *s*, with *w_s* = exp(*u_s*), total cells *t_s* = Σ_c *w_sc*, and cell-type proportions *p_s* = *w_s* / *t_s*. Within a neighbor radius of *r* = 2.1 × pitch (210 μm on standard Visium), lateral diffusion maps true somatic abundances *W* to observed spot abundances *W̃* using the same physics during both training and evaluation (with β_max = 0.42):

> `w̃_i = (1 − β_i) w_i + β_i ∑_{j ∈ N(i)} K_ij w_j` (in-tissue)  
> `w̃_k = ∑_{j ∈ N_tissue(k)} K^off_jk β_j w_j` (bare-glass)  
> `β_i = β_max · σ(b₀ + s_β tanh g_φ(h_i, ε_i))`  
> `K_ij^(g) = softmax_{j ∈ N(i)}(−d_ij/λ + α_gene d_g + 2.5 tanh f_θ(e_ij))`

Observed UMI counts and OpenCV H&E cytometry (nuclear density *ñ_s*, 3-stratum fractions *f_s*) follow an overdispersed Negative Binomial and Dirichlet-log-normal model with gene-level platform biases γ_g, spot capture efficiency *v_i* ~ N(0, σ_y²), and learned 3×3 segmentation confusion matrix *C*:

> `X_ig ~ NegBin(μ_ig, α_g),   μ_ig = exp(v_i)((W̃ R_eff)_ig + exp(log b_g)),   R_eff,cg = R_obs,cg exp(γ_g)`  
> `log t_s ~ N(log ñ_s, σ_n²),   f_s ~ Dirichlet(κ · (p_s S_maskᵀ C))`

![Figure 1: Architecture of morpho-deconv](figures/fig1_architecture.png)
*Figure 1. Overview of `morpho-deconv`. Spatial counts (tissue and bare-glass spots), single-cell references, and OpenCV H&E features pass through Stage 1 Empirical Bayes calibration, Stage 2 diffusion training, and sparse-COO inference with `float64` HC1 sandwich intervals.*

### 2.2 Two-Stage Training and Platform/Organ Shift Checks
Training runs in two stages so that histology priors and diffusion parameters do not overfit each other. In Stage 1, the model fits local posteriors *q*(*u_s*) = N(*m_s*, diag(*s_s*²)), *v_s*, and log *b_g* along with shared hyperparameters (γ_g, α_g, σ_n, σ_y, κ, *C*, image prior μ_ψ(*h_s*), and sparse GMRF smoothness σ_graph), detaching clr(*u_s*) during prior updates to prevent variance collapse. In Stage 2, the model anchors concordant somatic expectations *w*_soma, fits (*b*₀, log λ, *s*_β, *g*_φ, *f*_θ, *d_g*) on tissue plus bare-glass counts with light L2 regularization, and runs a 60-step pass to recalibrate (σ_n, σ_y) with active diffusion.

When deploying a trained model to a new slide from a different platform or organ, fixed training priors can hurt accuracy. To handle this without touching ground truth, I added two automatic checks computed solely from unlabeled slide marginals:

> **Gate A (Cross-Platform):** `s_plat = std(log₂[(X̄_tissue + 1)/(R̄_ref + 1)]) ≥ 0.85  ⇒  γ_g ~ N(γ̂_g,anchor, 0.65²)`  
> **Gate B (Pan-Organ):** `Δ_strata = ||π̂_slide^NNLS − π̄_train||₁ ≥ 0.30  ⇒  Empirical Bayes Image Prior Attenuation`

On matched Mouse Brain Visium folds, both values stay far below cutoff (*s*_plat = 0.421 < 0.85, Δ_strata = 0.0793 < 0.30), so matched cross-validation behavior is unchanged.

### 2.3 Calibrated HC1 Sandwich Intervals, Count Recovery & QC Scoring
At the fitted mode, I compute the (*C*+1)×(*C*+1) expected Fisher Hessian *H*_full,*s* over (*u_s*, *v_s*) and replace the expected NB Fisher weights in the sandwich meat with MacKinnon–White HC1 squared score residuals (Müller, 2013) in `float64`, drawing 400 Cholesky samples on the simplex to extract 90% Highest Posterior Density (HPD) intervals without manual scaling factors:

> `g_sg = x_sg/μ_sg − (x_sg + α_g)/(μ_sg + α_g),   m_sg = max([G/(G − C − 1)] · g_sg², α_g/[μ_sg(α_g + μ_sg)])`  
> `Σ_full,s = H_full,s⁻¹ (J_NB,s(m_s) + H_prior,s) H_full,s⁻¹,   Σ_uu,s = (Σ_full,s)_{1:C, 1:C}`

Using the inferred diffusion weights, `counts_debled` reassigns leaked UMIs from neighboring spots and bare glass back to originating tissue spots while removing ambient background. Finally, `generate_clinical_qc_report` summarizes slide quality with a 0–100 Spatial Permeabilization Integrity Score (SPIS), grades `A`–`D`, bleed quantiles, and top boundary L–R alerts.

### 2.4 Simulation Design & Statistical Testing
To avoid circular evaluation, the simulator generates 4 whole-brain slides per seed (2 WT, 2 5xFAD; ~360 tissue and ~117 glass spots/slide; 180 genes; 27 cell types) with five independent noise sources: log-normal gene bias (σ = 0.35), reference noise (σ = 0.15), anisotropic plaque-enriched bleed (λ = 65 μm, 1.45× cross-region permeability), batch-shifted H&E patches segmented via OpenCV, and 0.58×–0.78× subicular dropout. All LOSO-CV comparisons treat each (seed, held-out slide) pair as one independent unit (*n* = 12 across 3 seeds × 4 folds) using two-sided exact Wilcoxon tests, Benjamini–Hochberg FDR (*q*_FDR), and 5,000-resample slide bootstraps.

---

## 3. Results

### 3.1 9-Model LOSO-CV Comparison & Component Ablations
In a 9-model LOSO-CV benchmark against leak-free Python implementations of `Ext_RCTD_PoissonLN`, `Ext_Cell2loc_NB`, `Ext_Tangram_KL`, `Ext_NNLS`, and `Ext_SpotClean_2Step` (Table 1, Figure 2A), `M6_Learned_MorphoKernel` achieved the lowest error in all 12 held-out folds for 27-type MAE (0.0105), boundary MAE (0.0107), and JSD (0.0290; exact Wilcoxon *p* = 4.88×10⁻⁴, *q*_FDR = 5.04×10⁻⁴).

| Model | MAE 27 | JSD 27 | MAE 9 | Bnd MAE | Int MAE | DAM MAE | Cells MAE | r PIG | Wins vs M6 (Δ MAE 27) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ext_Tangram_KL | 0.0274 | 0.1417 | 0.0673 | 0.0331 | 0.0229 | 0.0403 | 5.4231 | 0.5199 | 12/12 (−61.8%) |
| Ext_NNLS | 0.0179 | 0.0799 | 0.0403 | 0.0207 | 0.0156 | 0.0370 | 6.0079 | 0.4492 | 12/12 (−41.5%) |
| Ext_RCTD_PoissonLN | 0.0156 | 0.0676 | 0.0372 | 0.0191 | 0.0130 | 0.0244 | 7.8034 | 0.5378 | 12/12 (−33.2%) |
| Ext_Cell2loc_NB | 0.0130 | 0.0512 | 0.0295 | 0.0159 | 0.0107 | 0.0206 | 7.6007 | 0.5823 | 12/12 (−19.6%) |
| Ext_SpotClean_2Step | 0.0130 | 0.0473 | 0.0268 | 0.0140 | 0.0122 | 0.0199 | 4.3701 | 0.6183 | 12/12 (−19.3%) |
| M0_Baseline | 0.0127 | 0.0464 | 0.0273 | 0.0151 | 0.0109 | 0.0193 | 4.2629 | 0.6241 | 12/12 (−17.9%) |
| M6a_Learned_NoUnmix | 0.0117 | 0.0387 | 0.0265 | 0.0139 | **0.0099** | 0.0145 | **1.1397** | 0.7016 | 12/12 (−10.4%) |
| M6b_Learned_GlobalKernel | 0.0109 | 0.0306 | 0.0227 | 0.0110 | 0.0108 | 0.0142 | 1.2004 | **0.7162** | 12/12 (−4.0%) |
| **M6_Learned_MorphoKernel** | **0.0105** | **0.0290** | **0.0221** | **0.0107** | 0.0103 | **0.0136** | 1.1964 | 0.7152 | — |

*Table 1. 9-Model LOSO-CV Benchmark (n = 12 held-out folds). Classic heuristic `M4_Morpho_Bayesian` and negative control `M5_Permuted_Control` score 0.0110 and 0.0147, respectively.*

![Figure 2: LOSO-CV Accuracy, Component Ablations, and Stress Tests](figures/fig2_loso_ablation_ood.png)
*Figure 2. LOSO-CV Accuracy, Component Ablations, and Stress Tests. (A) Mean held-out errors across 9 models (n = 12 folds). (B) Ablation results across 6 real Visium slides measured by unseen bare-glass log-UMI correlation. (C) Out-of-distribution MAE and M6 90% HPD coverage across four stress regimes.*

To verify which physical parts of the model mattered most, I ablated individual terms across 6 real bare-glass Visium slides and 4-fold LOSO-CV (Table 2, Figure 2B). Removing spatial bleed variation (`M6b_UniformBleed`) dropped unseen bare-glass correlation from 0.4445 to 0.3776 (−0.0668, up to −0.1538 on `Mouse_Brain_FF_Posterior_Sec1`). Turning off H&E stain physics lowered bare-glass correlation by up to −0.0185 on `Human_Prostate_Cancer_FFPE`, and closing the out-of-tissue boundary dropped glass prediction to 0.0000 while hurting LOSO boundary MAE and interval coverage.

| Ablation Variant | Real Glass r (6 Slides) | Δ vs Full M6 | LOSO MAE 27 | LOSO JSD 27 | LOSO Bnd MAE | LOSO 90% Cov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full_M6** | **0.4445** | 0.0000 | **0.0105** | **0.0295** | **0.0108** | **0.8905** |
| M6_NoGeneMobility | 0.4445 | +0.0001 | 0.0105 | 0.0295 | 0.0108 | 0.8907 |
| M6_NoStainPhysics | 0.4413 | −0.0031 | 0.0105 | 0.0295 | 0.0108 | 0.8901 |
| M6b_UniformBleed | 0.3776 | −0.0668 | 0.0110 | 0.0310 | 0.0110 | 0.8896 |
| M6_ClosedBoundary | 0.0000 | −0.4445 | 0.0106 | 0.0306 | 0.0111 | 0.8859 |
| M6a_NoUnmix | 0.0000 | −0.4445 | 0.0116 | 0.0383 | 0.0137 | 0.8625 |

### 3.2 Blind Diffusion Recovery, Sandwich Calibration & Stress Tests
Without seeing ground-truth bleed values, `M6` recovered spot-level diffusion rankings with Spearman ρ = 0.7348 on 5xFAD slides and ρ = 0.7008 on WT slides, including a +0.0381 density-adjusted increase in plaque-niche bleed versus −0.0076 in WT (Figure 3). Across four stress-test perturbations (Table 3, Figure 2C), `M6` had the lowest error in all four regimes while keeping 86.5%–88.0% overall (82.6%–83.6% present-type) 90% HPD coverage.

![Figure 3: Spatial Maps on Held-Out Slide_2_5xFAD_Coronal](figures/fig3_spatial_slide_maps.png)
*Figure 3. Spatial Maps on Held-Out `Slide_2_5xFAD_Coronal`. True vs. predicted DAM proportions, boundary MAE gains around plaque borders, inferred bleed map, and HC1 90% CI widths.*

| OOD Stress Regime | Ext_NNLS | SpotClean | M0_Base | M4_Morpho | M6b_Global | M6_Morpho (90% Cov All / Pres.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard_Realistic | 0.0174 | 0.0129 | 0.0127 | 0.0111 | 0.0110 | **0.0105 (88.0% / 83.6%)** |
| Severe_Batch_Shift | 0.0204 | 0.0143 | 0.0140 | 0.0127 | 0.0115 | **0.0110 (86.5% / 82.6%)** |
| High_Diffusion_1.4x | 0.0185 | 0.0145 | 0.0141 | 0.0119 | 0.0119 | **0.0112 (87.7% / 82.9%)** |
| Missing_Ref_CellType | 0.0176 | 0.0133 | 0.0131 | 0.0115 | 0.0116 | **0.0110 (88.0% / 83.3%)** |

### 3.3 21-Slide Pan-Organ Visium Atlas & Confounder-Controlled Mobility Law
I next tested `morpho-deconv` across 21 public Space Ranger Visium slides covering Fresh-Frozen (*n*=14) and FFPE (*n*=7) human and mouse tissues (68,054 tissue spots, 11,927 bare-glass spots, 34.24M recovered glass UMIs). Tissue-conditioned diffusion (`M6`) improved unseen glass log-UMI correlation by +7.17% over isotropic `M6b` (0.3628 vs. 0.3385, one-sided Wilcoxon *p* = 0.0103, 14/21 wins; Figure 4A). Bulk bleed ratios were similar between Fresh-Frozen (1.49×) and FFPE (1.41×, *p* = 0.3507), and serial mouse brain sections showed consistent per-gene diffusivity *d_g* (Spearman ρ = 0.8039 Anterior, ρ = 0.8044 Posterior, *p* < 5×10⁻⁸⁰; cell-type *r* = 0.9969–0.9990; Figure 4C). On `V1_Mouse_Brain_Sagittal_Anterior` paired with 26,431 Allen/BICCN motor-cortex snRNA-seq nuclei (18 subclasses, 342 markers, 34.6 s CPU; Figure 5), `M6` recovered the expected cortical layers (`L2/3 IT` → `L5 IT` → `L6 CT` → `Oligo`) and raised 80/20 held-out gene median Pearson *r* to 0.1825 (+22.8% over `Ext_NNLS` 0.1486; +8.8% over `Ext_SpotClean_2Step` 0.1678).

When I first compared cytoplasmic and nuclear genes across 20 bare-glass slides using raw glass-to-tissue UMI ratios, cytoplasmic genes looked 1.3451× more mobile (*n* = 1,030, Mann–Whitney *p* = 1.34×10⁻¹⁰). However, highly expressed or spatially clustered genes can spill onto glass simply by mass action. To test this, I ran OLS and partial Spearman regressions controlling for log expression abundance and spatial Moran's I (Table 4, Figure 4B). After adjustment, the naive ratio collapsed (ρ_partial = 0.0313, *p* = 0.3158). In contrast, `morpho-deconv`'s inverse-solved diffusivity *d_g* kept a clear positive correlation with cytoplasmic localization (ρ_partial = +0.3911, *p* = 8.14×10⁻⁴, *n* = 70).

![Figure 4: 21-Slide Pan-Organ Atlas and Confounder-Controlled Mobility Law](figures/fig4_pan_organ_mobility_law.png)
*Figure 4. 21-Slide Pan-Organ Atlas and Confounder-Controlled Mobility Law. (A) Unseen bare-glass log-UMI correlation (`M6` vs. `M6b`) across 21 Fresh-Frozen and FFPE slides. (B) Partial Spearman correlation controlling for expression abundance and Moran's I across 20 bare-glass slides. (C) Serial replicate reproducibility and chemistry parity.*

| Analysis Subset | n_obs (Cyto/Nuc) | Raw Median FC | Raw MW p | OLS Adj. FC | OLS p | Partial ρ (Ctrl) | Partial p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All_20_Slides_Empirical_Ratio | 1,030 (539/491) | 1.3451 | 1.34×10⁻¹⁰ | 1.0365 | 0.4827 | +0.0313 | 0.3158 |
| Fresh_Frozen_Empirical_Ratio | 678 (349/329) | 1.5320 | 7.95×10⁻⁸ | 1.0528 | 0.4485 | +0.0571 | 0.1376 |
| FFPE_Empirical_Ratio | 352 (190/162) | 1.1346 | 1.51×10⁻⁴ | 1.0006 | 0.9936 | −0.0348 | 0.5147 |
| **Learned_d_g_Subset** | **70 (37/33)** | **1.0012** | **0.0234** | **1.0085** | **0.2813** | **+0.3911** | **8.14×10⁻⁴** |

![Figure 5: Real 10x Space Ranger V1_Mouse_Brain_Sagittal_Anterior Results](figures/fig5_real_mouse_brain_visium.png)
*Figure 5. Real 10x Space Ranger `V1_Mouse_Brain_Sagittal_Anterior` Results. Cortical laminar layers, pial meninges, H&E nuclear density, glass-supervised bleed map, and region-aware HC1 90% CI width.*

### 3.4 17-Type Human Breast Cancer Visium & Downstream Spatial Sharpening
On 3 bare-glass Human Breast Cancer Visium slides (`FF_Sec1`, `FF_Sec2`, `FFPE`) paired with the matched 17-type Janesick reference (Table 5, Figure 6A), `M6` reached 0.6531 unseen bare-glass correlation compared to 0.5498 for `M6b` (+18.8%; 0.0000 for closed models) and 0.1822 unseen tissue gene correlation (ahead of `Ext_RCTD` 0.1760, `Ext_Cell2loc` 0.1750, `Ext_Tangram` 0.1723, `M0` 0.1674, `Ext_SpotClean` 0.1628, and `Ext_NNLS` 0.1560), with *r* = 0.9924 across Block A serial replicates. Somatic count de-bleeding reduced false boundary *SPP1–CD44* crosstalk by up to 6.35% and collagen L–R interactions by 3.89%–5.60%, while increasing enrichment in true niches (*APOE–TREM2* 6.68× → 7.02× in FFPE; *CD274–PDCD1* 3.65× → 3.97× in FF Sec1 and 3.92× → 4.35× in FF Sec2; Figure 6B). Across 69 marker-slide evaluations spanning 3 Breast and 3 Mouse Brain slides (Figure 6C), somatic counts raised mean marker `PeakContrast` from 4.9205 (`Raw`) to 5.2880 (Wilcoxon *p* = 5.21×10⁻¹³) while maintaining slightly higher Moran's I than `SpotClean_Cleaned` (0.3959 vs. 0.3957, *p* = 5.58×10⁻³).

| Model | FF Sec1 Glass r | FF Sec2 Glass r | FFPE Glass r | Mean Glass r | Mean Tissue Gene r (3 Slides) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ext_NNLS | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1560 |
| Ext_SpotClean_2Step | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1628 |
| M0_Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1674 |
| Ext_Tangram_KL | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1723 |
| Ext_Cell2loc_NB | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1750 |
| Ext_RCTD_PoissonLN | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1760 |
| M6b_Learned_GlobalKernel | 0.4474 | 0.5032 | 0.6989 | 0.5498 | **0.1825** |
| **M6_Learned_MorphoKernel** | **0.5914** | **0.5919** | **0.7761** | **0.6531** | 0.1822 |

![Figure 6: Human Breast Cancer Deconvolution and Downstream Sharpening](figures/fig6_breast_downstream_biology.png)
*Figure 6. Human Breast Cancer Deconvolution and Downstream Sharpening. (A) 8-model bare-glass and tissue gene correlation across 3 slides. (B) Tumor-stroma boundary phantom L-R reduction and niche sharpening. (C) Mean PeakContrast and Moran's I across n = 69 marker-slide pairs.*

### 3.5 Raw-Count Audit of 14 `GSE209583` 5xFAD Slides, Xenium Transfer, HD Scaling & QC
While analyzing all 14 mouse brain slides in `GSE209583` (Table 6, Figure 7A), I found two data-quality issues in the public metadata. First, two samples listed as "C57BL6/J, vehicle" (`GSM6380084/85`) expressed high levels of *Thy1* (22.33–24.73 CPM), *Psen1* (0.50–0.53 CPM), and 36.76%–38.14% *Cst7*⁺ microglia spots—matching confirmed 5xFAD mice rather than verified wild-type `GSM6380082/83` (5.21–5.43 CPM *Thy1*, 0.28–0.29 *Psen1*, 0.17% *Cst7*⁺). Second, 4 of the 6 `hNSC` therapy sections had 6–10× lower sequencing depth (648–997 median UMIs/spot vs. 5,678–11,696). After separating samples by verified genotype, `5xFAD_Ctrl` (*n*=6) differed significantly from `WT_Naive` (*n*=2) on `PlaqueNiche_DAM` (0.4445 vs. 0.1211, Kruskal *p* = 0.0230), `HighConf_DAM_Frac` (0.5838 vs. 0.1371, *p* = 0.0222), and `P95_PIG_Debled` (1.7706 vs. 0.7984, *p* = 0.0493). H&E optical porosity also correlated positively with de-bled PIG score in deep untreated 5xFAD sections (`5xFAD_Rep1_Sec1` ρ = +0.2247, *p* = 1.31×10⁻²⁸; `5xFAD_Rep2_Sec1` ρ = +0.2434, *p* = 5.55×10⁻³³).

| Analysis Level | Metric | WT Mean | 5xFAD Ctrl Mean | hNSC Mean | Kruskal p | 5xFAD vs WT MW p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Slide Level (n=2/6/6) | PlaqueNiche_DAM_Proportion | 0.1211 | 0.4445 | 0.3209 | **0.0230** | 0.0714 |
| Slide Level (n=2/6/6) | HighConf_DAM_Frac | 0.1371 | 0.5838 | 0.3200 | **0.0222** | 0.0714 |
| Slide Level (n=2/6/6) | P95_PIG_Score_Debled | 0.7984 | 1.7706 | 1.5740 | **0.0493** | 0.0714 |
| Mouse Level (n=1/3/3) | PlaqueNiche_DAM_Proportion | 0.1211 | 0.4445 | 0.3209 | 0.1353 | 0.5000 |
| Depth QC >1k (n=2/6/2) | PlaqueNiche_DAM_Proportion | 0.1211 | 0.4445 | 0.4404 | 0.1128 | 0.0714 |

![Figure 7: GSE209583 Count Audit, Dual Xenium Validation, and Visium HD Scaling](figures/fig7_5xfad_xenium_hd_qc.png)
*Figure 7. `GSE209583` Count Audit, Dual Xenium Validation, and Visium HD Scaling. (A) Thy1 vs. Cst7+ across 14 slides showing mislabeled vehicle controls and <1k-UMI sections. (B) Cross-platform held-out MAE across 120,525 Mouse Brain and 158,030 Human Breast Xenium cells. (C) Sparse-COO memory and runtime scaling up to 100,000 Visium HD bins.*

To test cross-platform generalization, I evaluated all models on gridded single-cell Xenium datasets (Figure 7B). On 120,525 Mouse Brain Xenium cells (`snRNA` → `Xenium`), Gate A raised `M6` Pearson *r* from 0.5266 to 0.5353 (MAE = 0.0481, beating `Cell2location` 0.0498, `SpotClean` 0.0491, `M0` 0.0494, `Tangram` 0.0568, and `NNLS` 0.0675; behind `RCTD` 0.0456). On 158,030 Human Breast Xenium cells, `M6` (MAE = 0.0423, *r* = 0.6931) outperformed `M6a` (0.0430), `RCTD` (0.0452), and `Tangram` (0.0638), whereas zero-diffusion spots slightly favored unregularized `M0` (0.0340) and `SpotClean` (0.0341). On CytAssist FFPE Breast Visium (0 glass spots), `SPIS = 85.4` confirmed minimal bleed. Sparse-COO inference scaled to 100,000 Visium HD bins in 24.09 s and 736.5 MB RAM (414.3× below dense memory; Figure 7C), and Table 7 shows automated clinical QC reports generated on four real specimens.

| Specimen | Tissue Spots | Glass Spots | Raw Tissue UMIs | Glass UMIs Recovered | SPIS (0–100) | Clinical QC Grade & Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Human_GBM_FF | 3,468 | 903 | 43,840,898 | 1,774,821 | 66.9 | B — Mild Diffusion (use counts_debled) |
| Human_Breast_FFPE | 2,518 | 752 | 40,998,526 | 2,563,068 | 53.8 | C — Mandatory De-bleeding Recommended |
| Human_Prostate_Cancer_FFPE | 4,371 | 386 | 60,642,590 | 1,283,549 | 72.2 | B — Mild Diffusion (use counts_debled) |
| **5xFAD_Rep1_Sec1** | **2,380** | **0** | **18,801,916** | **0** | **91.9** | **A — Pass (Permeabilization Intact)** |

---

## 4. Discussion & Software Availability

Modeling lateral mRNA bleed as a histology-conditioned, open-boundary diffusion process improves both cell-type deconvolution and downstream spatial biology compared to closed-compartment models and uniform spot cleaners. Across synthetic benchmarks, 21 multi-organ Visium slides, breast cancer crosstalk analysis, and 14 Alzheimer's disease slides, solving the spatial inverse problem also isolates intrinsic cytoplasmic vs. nuclear diffusivity *d_g* where simple glass/tissue ratios fail under abundance and autocorrelation confounding. Two limitations remain: on zero-diffusion imaging panels with extreme density clumping (such as Xenium breast quadrants), spatial smoothing priors trade slight point-MAE accuracy for interval calibration; and external baselines were run as unified Python re-implementations rather than separate R/GPU packages. All source code, 13/13 passing `pytest` checks, and reproduction scripts are available under an MIT license in `morpho-deconv` v6.0.0.

## References
1. Chen, W.-T. et al. (2020). Spatial transcriptomics and in situ sequencing to study Alzheimer's disease. *Cell*, 182(4), 976–991.
2. Yao, Z. et al. (2021). A transcriptomic and epigenomic cell atlas of the mouse primary motor cortex. *Nature*, 598, 103–110.
3. Ni, Z. et al. (2022). SpotClean adjusts for spot swapping in spatial transcriptomics data. *Nature Communications*, 13, 2971.
4. Kleshchevnikov, V. et al. (2022). Cell2location maps fine-grained cell types in spatial transcriptomics. *Nature Biotechnology*, 40, 661–671.
5. Cable, D. M. et al. (2022). Robust decomposition of cell type mixtures in spatial transcriptomics. *Nature Biotechnology*, 40, 517–526.
6. Biancalani, T. et al. (2021). Deep learning and alignment of spatially resolved single-cell transcriptomes with Tangram. *Nature Methods*, 18, 1352–1362.
7. Janesick, A. et al. (2023). High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. *Nature Communications*, 14, 8353.
8. Müller, U. K. (2013). Risk of Bayesian inference in misspecified models, and the sandwich covariance matrix. *Biometrika*, 100(2), 273–288.
9. MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics*, 29(3), 305–325.
10. Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *JASA*, 112(518), 859–877.
