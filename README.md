# Morpho-Bayesian-Deconv (`morpho_deconv` v6.0.0)

**Morphology-Coupled Spatial Transcriptomics De-bleeding, Somatic UMI Recovery, & Quantitative Cell-Type Deconvolution**

## Manuscript & Reproducible Paper (`paper/` & `docs/`)
- **GitHub-Readable Manuscript (with embedded figures):** [paper/morpho_deconv_paper_v6.md](paper/morpho_deconv_paper_v6.md)
- **Compiled Preprint PDF (click "View raw" to download if large):** [paper/morpho_deconv_paper_v6.pdf](paper/morpho_deconv_paper_v6.pdf)
- **LaTeX Source & Bibliography:** [paper/morpho_deconv_paper.tex](paper/morpho_deconv_paper.tex) & [paper/references.bib](paper/references.bib)
- **Glossary & File Guide:** [GLOSSARY.md](GLOSSARY.md)
- **Companion Documents:** [docs/research_executive_summary_v6.pdf](docs/research_executive_summary_v6.pdf) | [docs/technical_reference_guide_v6.pdf](docs/technical_reference_guide_v6.pdf) | [docs/technical_faq_and_brief_v6.pdf](docs/technical_faq_and_brief_v6.pdf)
- **Rebuild Figures & PDFs Locally:**
  ```bash
  python paper/generate_paper_figures.py
  python paper/build_paper_pdf.py
  python paper/build_big_docs_v6.py
  ```

`morpho-deconv` solves the **coupled spatial inverse problem** in capture-based spatial transcriptomics (10x Visium FF/FFPE, CytAssist, and Visium HD): jointly deconvolving true somatic gene expression and cell-type abundances while recovering lateral mRNA diffusion across porous H&E tissue microenvironments and bare-glass capture boundaries.

Unlike spot-cleaning heuristics (e.g., `SpotClean`) that treat lateral diffusion as isotropic noise decoupled from histology, or pure deconvolution solvers (`RCTD`, `Cell2location`, `Tangram`, `NNLS`) that model capture spots as closed compartments (`0%` out-of-tissue diffusion), `morpho-deconv` embeds:
1. **Stain-Coupled Anisotropic Diffusion Kernel (`MorphoKernel`):** Modulates lateral transcript decay using Beer–Lambert H&E optical porosity (`epsilon`), nuclear packing density, and tissue-edge anisotropy.
2. **Open-Boundary Flux Conservation + Bare-Glass Sentinel Supervision:** Uses surrounding bare-glass (`in_tissue == 0`) capture spots as biophysical boundary sensors while conserving somatic UMI mass back to originating spots (`counts_debled`).
3. **Empirical Bayes Dual-Regime Adaptation (v6.0.0):** Automatically detects severe cross-platform log-fold shift (`s_plat >= 0.85`, Gate A) and heterogeneous pan-organ composition strata shift (`strata_l1 >= 0.30`, Gate B) using leakage-free slide statistics without disturbing matched cohort inference.
4. **Deployable Clinical Spatial Permeabilization QC (`generate_clinical_qc_report`):** Produces per-slide **Spatial Permeabilization Integrity Scores (`SPIS` 0–100)**, Action Grades (`A`–`D`), bleed quantiles, ambient/glass UMI accounting, and boundary phantom L–R alerts in JSON + Markdown.

---

## Core Validation Summary (`v4.0`–`v6.0.0`)

### 1. Cohort Leave-One-Slide-Out CV (8-Model Head-to-Head, 3 Seeds × 4 Folds = 12 Paired Folds)
Evaluated across held-out mouse brain Visium slides against leak-free re-implementations of external baselines (`Ext_RCTD_PoissonLN`, `Ext_Cell2loc_NB`, `Ext_Tangram_KL`, `Ext_NNLS`, `Ext_SpotClean_2Step`, plus `M0_Baseline`, `M6a_NoUnmix`, `M6b_GlobalKernel`):
- **`M6_Learned_MorphoKernel`**: **`MAE_27 = 0.0105`**, **`JSD = 0.0290`**, **`Boundary MAE = 0.0107`**, **`DAM MAE = 0.0136`**
- Swept **12/12 paired folds** against all 8 competing models (`Wilcoxon p = 4.88e-4`, Benjamini–Hochberg `FDR q = 5.04e-4`).

### 2. Mechanistic Biophysical Component Ablation (`results_v6/`)
Ablation hooks (`ablate_gene_mobility`, `ablate_stain_physics`, `ablate_open_boundary`) isolate each physical term on both **6 real bare-glass 10x Visium slides** (`biophysical_ablation_real_visium.csv`) and **4-fold Cohort LOSO-CV** (`biophysical_ablation_loso.csv`):

| Variant | Real Visium Glass `r` (Mean, 6 slides) | `Δ Glass r` vs Full `M6` | LOSO `MAE_27` | LOSO `JSD_27` | LOSO `MAE_Boundary` | LOSO `90% Cov` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full_M6`** | **`0.4445`** | `0.0000` | **`0.0105`** | **`0.0295`** | **`0.0108`** | **`0.8905`** |
| `M6_NoStainPhysics` | `0.4413` | `-0.0031` | `0.0105` | `0.0295` | `0.0108` | `0.8901` |
| `M6b_UniformBleed` | `0.3776` | `-0.0668` | `0.0110` | `0.0310` | `0.0110` | `0.8896` |
| `M6_ClosedBoundary` | `0.0000` | `-0.4445` | `0.0106` | `0.0306` | `0.0111` | `0.8859` |
| `M6a_NoUnmix` | `0.0000` | `-0.4445` | `0.0116` | `0.0383` | `0.0137` | `0.8625` |

- Removing tissue-coupled anisotropic heterogeneity (`M6b_UniformBleed`) drops unseen bare-glass UMI prediction by `-0.0668` overall (up to `-0.1538` on `Mouse_Brain_FF_Posterior_Sec1`), while ablating stain optical physics reduces glass correlation across structured FFPE/brain tissues (up to `-0.0185` on `Human_Prostate_Cancer_FFPE`).

### 3. Pan-Organ 21-Slide Visium Atlas & Confounder-Controlled Fickian Mobility Law
- **21/21 bare-glass Space Ranger slides (`68,054` tissue + `11,927` glass spots; `34.24M` glass UMIs recovered):**
  - `M6_Learned_MorphoKernel` unseen bare-glass log-UMI `r = 0.3628` vs isotropic `M6b = 0.3385` (`+7.17%`, paired one-sided Wilcoxon `p = 0.0103`), while Fresh-Frozen (`1.49x`) and FFPE (`1.41x`) share comparable bulk mobility (`p = 0.351`).
  - Serial-section reproducibility on Mouse Brain: learned per-gene diffusivity Spearman $\rho = 0.8039$ (Anterior) and $\rho = 0.8044$ (Posterior), $p < 5 \times 10^{-80}$; cell-type proportion correlation $r = 0.997\text{–}0.999$.
- **Confounder-Controlled Transcript Mobility Law (`results_v6/transcript_mobility_confounder_controlled_law.csv`, 20 bare-glass slides):**
  - Naive bare-glass/tissue UMI ratios appear strongly cytoplasmic-enriched in raw Mann–Whitney tests (`1.345x` median fold-change, `n = 1,030`, `p = 1.34e-10`; `1.532x` Fresh-Frozen `p = 7.95e-8`; `1.135x` FFPE `p = 1.51e-4`), **but collapse after controlling for transcript expression abundance and spatial Moran's I** (`OLS_Adj_FC = 1.0365`, `p = 0.483`; `Partial_Spearman_rho = 0.0313`, `p = 0.316`).
  - Crucially, **`morpho-deconv`'s inverse-solved per-gene diffusion coefficient `d_g`** (`n = 70` paired cytoplasmic/nuclear genes) retains a statistically significant positive correlation with cytoplasmic localization **even after controlling for both abundance and spatial autocorrelation (`Partial_Spearman_rho = +0.3911`, `p = 8.14e-4`)**, proving that spatial inverse modeling isolates true intrinsic transcript diffusivity from boundary/abundance confounding.

### 4. Matched 17-Type Human Breast Cancer Visium & Downstream Biological De-bleeding (`results_v6/`)
Evaluated on **3 bare-glass Human Breast Cancer Visium slides** (`Human_Breast_FF_Sec1`, `Human_Breast_FF_Sec2`, `Human_Breast_FFPE`) using the matched **17-type Janesick scRNA-seq reference** plus **3 Mouse Brain planes** (`n = 69` marker-slide pairs):
- **Unseen Bare-Glass & Held-Out Tissue Expression (`breast_cancer_17type_visium_benchmark.csv`):**
  - `M6_Learned_MorphoKernel` achieves **`0.6531` unseen bare-glass UMI `r`** vs `M6b = 0.5498` (`+18.8%` relative gain; `0.0000` for all 6 external models) and **`0.1822` unseen tissue gene `r`** (ahead of `Ext_RCTD = 0.1760`, `Ext_Cell2loc = 0.1750`, `Ext_Tangram = 0.1723`, `M0 = 0.1674`, `Ext_SpotClean = 0.1628`, `Ext_NNLS = 0.1560`), with **`r = 0.9924`** serial-section reproducibility (`Block_A Sec1 vs Sec2`).
- **Tumor–Stroma Ligand–Receptor Phantom De-bleeding (`breast_cancer_tumor_stroma_lr_debleeding.csv`):**
  - Eliminates up to **`6.35%`** phantom `SPP1–CD44` and **`3.9%–5.6%`** `COL1A1/2–ITGB1/CD44` false crosstalk at tumor–stroma margins while sharpening true niche fold-enrichment (`APOE–TREM2` `6.68x -> 7.02x` in FFPE; `CD274–PDCD1` `3.65x -> 3.97x` in FF Sec1 and `3.92x -> 4.35x` in FF Sec2).
- **Spatial Peak Contrast vs. Autocorrelation (`downstream_morans_i_and_domain_sharpening.csv`):**
  - Across `n = 69` marker-slide evaluations, somatic count de-bleeding (`MorphoDeconv_Somatic`) increases marker **`PeakContrast` from `4.9205` (`Raw_SpaceRanger`) to `5.2880`** (`Wilcoxon p = 5.21e-13`) while preserving higher spatial coherence than `SpotClean` (`Moran's I = 0.3959` vs `0.3957`, `p = 5.58e-3`).

### 5. Forensic Transgene & Sequencing-Depth Audit across All 14 `GSE209583` `5xFAD` Slides (`results_v6/`)
- **Genomic Verification (`gse209583_transgene_forensic_audit.csv`):** Discovered that `GSM6380084/85` (labeled `C57BL6/J, vehicle` in GEO metadata) express **`22.33–24.73 CPM` `Thy1`**, **`0.50–0.53 CPM` `Psen1`**, and **`36.76%–38.14%` `Cst7+` spots** (vs `5.21–5.43 CPM` `Thy1`, `0.28–0.29` `Psen1`, `0.17%` `Cst7+` in verified wild-type `GSM6380082/83`), confirming their genetic `5xFAD_Vehicle` background, and identified severe sequencing-depth stratification (`648–997` median UMIs/spot in 4/6 `hNSC` sections vs `5,678–11,696` in remaining sections).
- **Verified Arm & Mouse-Level Statistics (`gse209583_verified_arm_and_mouse_stats.csv`):** `5xFAD` control (`n = 6`) vs confirmed `WT` (`n = 2`) shows significant separation in `PlaqueNiche_DAM_Proportion` (`0.4445` vs `0.1211`, Kruskal `p = 0.0230`), `HighConf_DAM_Frac` (`0.5838` vs `0.1371`, `p = 0.0222`), and `P95_PIG_Score_Debled` (`1.7706` vs `0.7984`, `p = 0.0493`), alongside positive Beer–Lambert H&E porosity-PIG colocalization (`Porosity_vs_PIG Spearman rho = +0.2247`, `p = 1.31e-28` in `5xFAD_Rep1_Sec1` and `+0.2434`, `p = 5.55e-33` in `5xFAD_Rep2_Sec1`).

### 6. Cross-Platform Single-Cell Xenium Stress Testing & Scalability (`results_v5/`, `results/`, `results_stress/`)
- **Mouse Brain Xenium (`120,525` cells, 18 types, `snRNA -> Xenium`):** Gate A improves `M6` Pearson correlation (`0.5266 -> 0.5353`) with **`MAE = 0.0481`** (`Boundary = 0.0437`, `JSD = 0.2016`), outperforming `Ext_Cell2loc_NB` (`0.0498`), `Ext_SpotClean_2Step` (`0.0491`), `M0_Baseline` (`0.0494`), `Ext_Tangram_KL` (`0.0568`), and `Ext_NNLS` (`0.0675`), trailing only within-gene-variance weighted `Ext_RCTD_PoissonLN` (`0.0456`).
- **Human Breast Cancer Xenium (`158,030` annotated cells, 17 types, `L1 = 0.204` inter-quadrant shift):** `M6_Learned_MorphoKernel` (`MAE = 0.0423`, `Pearson_r = 0.6931`) outperforms `M6a_NoUnmix` (`0.0430`), `Ext_RCTD_PoissonLN` (`0.0452`), and `Ext_Tangram_KL` (`0.0638`), while unregularized spot solvers (`M0 = 0.0340`, `SpotClean = 0.0341`) lead on zero-diffusion synthetic grids.
- **CytAssist Breast Held-Out (`0` glass spots):** `SPIS = 85.4` cleanly reports minimal ambient contamination.
- **Visium HD Matrix-Free Scalability:** **`24.09 s`** runtime and **`736.5 MB`** peak RAM at **`100,000` Visium HD bins** vs `305.2 GB` dense tensor memory (`414x` reduction).
- **OOD Posterior Calibration:** **`86.5%–88.0%`** empirical 90% HPD credible-interval coverage across 4 out-of-distribution stress regimes.

---

## Installation & Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```

### CLI: Somatic De-bleeding, Deconvolution & Clinical QC Reports

```bash
morpho-deconv run-visium \
  --visium-dir /path/to/spaceranger_outs \
  --ref-h5ad /path/to/reference.h5ad \
  --celltype-col cell_type \
  --out-dir outputs/sample_01 \
  --slide-id Sample_01
```

Each run writes:
- `Sample_01_deconvolved.h5ad` (with `layers["counts_debled"]`, `obsm["cell_type_proportions"]`, `obsm["hpd_low"]`, `obsm["hpd_high"]`, `obs["spis_beta"]`)
- `Sample_01_clinical_qc.json` and `Sample_01_clinical_qc_report.md` (SPIS integrity score, actionable QC grade, UMI recovery accounting, and top boundary phantom L–R alerts)

### Showcase Clinical QC Reports (`results_v6/clinical_qc_reports/`)
Generated via `scripts/generate_clinical_qc_showcase.py`:

| Specimen | Tissue Spots | Glass Spots | Raw Tissue UMIs | Glass UMIs Recovered | `SPIS` Score | Grade & Recommended Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Human_GBM_FF` | `3,468` | `903` | `43,840,898` | `1,774,821` | `66.9` | **B** — Mild lateral diffusion; use `counts_debled` for boundary L–R |
| `Human_Breast_FFPE` | `2,518` | `752` | `40,998,526` | `2,563,068` | `53.8` | **C** — Mandatory somatic de-bleeding prior to crosstalk calling |
| `Human_Prostate_Cancer_FFPE` | `4,371` | `386` | `60,642,590` | `1,283,549` | `72.2` | **B** — Mild lateral diffusion; use `counts_debled` for boundary L–R |
| `5xFAD_Rep1_Sec1` | `2,380` | `0` | `18,801,916` | `0` | `91.9` | **A** — Pass; tissue permeabilization intact |
