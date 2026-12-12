# Repository Glossary, Version History & File Guide

A complete guide to every version, file, and key term in **`morpho-deconv` (`morpho-bayesian-deconv`)**.

---

## 1. Version History

| Version | Date | Git Ref | Summary |
| :--- | :--- | :--- | :--- |
| **`v1` Prototype** | 2026-11-05 | `backup_v1` | Single-file prototype (`morpho_bayesian_deconv.py`) introducing `M0`–`M5` ablations, OpenCV nuclear segmentation, and initial `adj_bleed` unmixing. |
| **`v3.0.0`** | 2026-11-23 | `96cf730` | Modular Python package (`src/morpho_deconv/`): unified Variational Empirical Bayes model, `float64` Müller (2013) HC1 sandwich 90% HPD intervals, Visium I/O, OOD stress suite, and `pytest` suite. |
| **`v3.1.0`** | 2026-11-24 | `05d3d74` | Added Stage-2c dispersion recalibration, `Ext_NNLS` / `Ext_SpotClean_2Step` baselines, `float32`/sparse graph speedups, GitHub Actions CI, and real Mouse Brain Visium demo. |
| **`v3.1.0` (trimmed)** | 2026-11-24 | `a89dea9` | Removed legacy stubs/dead code (`-34%` LOC), deduplicated results, and tightened `README.md`. |
| **`v3.1.0` (Visium + Allen)** | 2026-11-25 | `6a51666` | Validated real 10x Space Ranger `V1_Mouse_Brain_Sagittal_Anterior` paired with Allen/BICCN MOp snRNA-seq (`18` subclasses); added MIT `LICENSE` and architecture visuals. |
| **`v4` / `v5` Prep** | 2026-12-06 | `9765990` | Fixed isolated-spot mass conservation, sparse `.h5ad` OOM, Pandas 3 `in_tissue` parsing, and metric guards. |
| **`v6.0.0`** | 2026-12-11 | Current | Added Empirical Bayes cross-platform/pan-organ shift checks (Gate A & B), mechanistic ablation hooks, 21-slide pan-organ atlas + confounder-controlled mobility law, 17-type Breast Cancer Visium + L–R de-bleeding + `PeakContrast`, `GSE209583` 14-slide raw-count audit, 278k-cell Dual Xenium stress tests, 100k-bin Visium HD scaling, clinical SPIS QC reports, and `paper/` + `docs/` PDFs. |

---

## 2. File-by-File Guide

### Root Files
- `README.md` — Project overview, verified benchmarks, installation, and quickstart CLI commands.
- `GLOSSARY.md` — This version history, file directory guide, and key term glossary.
- `pyproject.toml` — Package metadata, dependencies, CLI entry point (`morpho-deconv`), and `pytest` configuration (`v6.0.0`).
- `LICENSE` — MIT open-source license.
- `.gitignore` — Excludes `.venv/`, `data/`, `*.h5ad`, and Python cache files from GitHub.

### Core Package (`src/morpho_deconv/`)
- `__init__.py` — Package exports (`__version__ = "6.0.0"`, model, de-bleeding, and QC report APIs).
- `learned.py` — Core sparse-COO two-stage Variational Empirical Bayes model (`LearnedBleedModel`), Beer–Lambert optical porosity kernel, Gate A/B shift checks, ablation hooks, and `float64` Müller (2013) HC1 sandwich covariance.
- `debleed.py` — Mass-conserving somatic UMI recovery (`counts_debled`), Spatial Permeabilization Integrity Score (`SPIS`), and `generate_clinical_qc_report()` (JSON + Markdown).
- `baselines.py` — Leak-free Python re-implementations of external comparators (`Ext_NNLS`, `Ext_SpotClean_2Step`, `Ext_RCTD_PoissonLN`, `Ext_Cell2loc_NB`, `Ext_Tangram_KL`).
- `vision.py` — OpenCV HSV/Otsu nuclear cytometry (`segment_patch_nuclei`), 3-stratum mask extraction, 64-d stain texture features, and Beer–Lambert optical porosity.
- `graphs.py` — Sparse COO spatial neighbor graph builder (`build_spatial_graphs`) linking in-tissue spots and bare-glass border sentinels (`in_tissue == 0`).
- `io.py` — 10x Space Ranger Visium directory and AnnData (`.h5ad`) loaders and exporters.
- `classical.py` — Classical ablation models (`M0_Baseline`, `M1_Cellpose_Prior`, `M2_PLIP_Prior`, `M3_Isotropic_Graph`, `M4_Morpho_Bayesian`, `M5_Permuted_Control`).
- `simulator.py` — Synthetic whole-brain cohort generator (WT & 5xFAD) with platform bias, anisotropic bleed, and OpenCV H&E patch rendering.
- `benchmark.py` — Multi-seed Leave-One-Slide-Out Cross-Validation (LOSO-CV) runner and paired statistical test suite.
- `stress.py` — 4-regime out-of-distribution (OOD) perturbation stress benchmark (`Standard_Realistic`, `Severe_Batch_Shift`, `High_Diffusion_1.4x`, `Missing_Ref_CellType`).
- `metrics.py` — Evaluation metrics (`MAE_27`, `JSD_27`, `MAE_Boundary`, `MAE_Interior`, `MAE_DAM`, `Coverage_90`, `evaluate_slide`).
- `plotting.py` — Diagnostic spatial map and benchmark plotting utilities.
- `types.py` — Shared typed dataclasses for slides, graphs, and model outputs.
- `cli.py` — Command-line interface (`morpho-deconv run-visium`, `benchmark`, `stress`).

### Automated Tests (`tests/`)
- `test_scientific_validity.py` — Verifies zero ground-truth leakage under NaN-masking, bitwise train/eval kernel parity, matched-cohort gate silence, ablation hooks, sparse mass conservation, and clinical QC output.
- `test_baselines.py` — Verifies leak-free behavior and output shapes of all external baseline comparators.
- `test_visium_io.py` — Verifies Space Ranger / AnnData `.h5ad` round-trip loading, sparse reference handling, and `in_tissue` parsing.

### Experiment & Reproduction Scripts (`scripts/`)
- `run_expanded_baselines_loso.py` — 9-model head-to-head LOSO-CV benchmark (`results_v5/`).
- `run_biophysical_ablation_study.py` — Component ablation across 6 real Visium slides and 4-fold LOSO-CV (`results_v6/`).
- `run_pan_organ_chemistry_atlas.py` — 21-slide Fresh-Frozen vs. FFPE bare-glass atlas (`results_v5/`).
- `run_transcript_mobility_physics_law.py` — Confounder-controlled Fickian mobility test across 20 bare-glass slides (`results_v6/`).
- `run_downstream_biology_validation.py` — 17-type Human Breast Cancer Visium benchmark, tumor–stroma L–R de-bleeding, and `PeakContrast` / `Moran's I` sharpening (`results_v6/`).
- `run_gse209583_forensic_analysis.py` — 14-slide `GSE209583` 5xFAD raw-count transgene, depth-QC, mouse-level, and porosity colocalization audit (`results_v6/`).
- `run_human_breast_xenium_visium_benchmark.py` — Dual single-cell Xenium (Mouse Brain + Human Breast) & CytAssist Breast benchmark (`results_v5/`).
- `benchmark_scalability_visium_hd.py` — Matrix-free sparse-COO scaling benchmark from `500` to `100,000` Visium HD bins (`results/`).
- `generate_clinical_qc_showcase.py` — Generates showcase clinical SPIS QC reports on 4 real tissues (`results_v6/clinical_qc_reports/`).
- `fetch_visium_mouse_brain.py`, `run_multislide_visium_v4.py`, `run_xenium_and_5xfad_validation.py`, `run_full_14slide_5xfad_trial.py` — Supporting public dataset fetchers and validation runners (`results_visium_demo/`, `results_v4_validation/`, `results_v5/`).

### Manuscript & Companion PDFs (`paper/` & `docs/`)
- `paper/morpho_deconv_paper_v6.pdf` — Compiled 10-page `v6.0.0` research manuscript.
- `paper/morpho_deconv_paper.tex` & `paper/references.bib` — LaTeX source and BibTeX references.
- `paper/morpho_deconv_paper_v6.md` & `paper/morpho_deconv_paper.html` — Markdown and HTML versions of the manuscript.
- `paper/generate_paper_figures.py`, `paper/build_paper_pdf.py`, `paper/build_big_docs_v6.py` — Reproduction scripts for all figures, STIX equations, and PDFs.
- `paper/figures/fig1_*.png` – `fig7_*.png` — All 7 publication figures.
- `paper/equations/eq1_*.svg` – `eq4_*.svg` — Typeset STIX SVG equations.
- `docs/science_fair_submission_v6.pdf` — 4-page ISEF/Science Fair submission package (`245`-word abstract, hypotheses, results, safety statement).
- `docs/complete_study_guide_v6.pdf` — 3-page study guide covering biology, math, ablations, `v6.0.0` findings, and mastery quiz.
- `docs/judge_pitch_playbook_v6.pdf` — 2-page judging playbook with timed pitches, Q&A defense, and codebase map.
- `docs/*.png` — Pipeline and architecture diagrams.

### Output Directories (`results*`)
- `results/` — LOSO-CV metrics, HC1 calibration, beta recovery, and Visium HD scaling CSVs/PNGs.
- `results_stress/` — 4-regime OOD stress metrics and calibration CSVs/PNG.
- `results_visium_demo/` — `V1_Mouse_Brain_Sagittal_Anterior` + Allen snRNA-seq deconvolution and held-out gene benchmark.
- `results_v4_validation/` — Initial 4-slide `GSE209583` 5xFAD vs. WT validation and Xenium benchmark.
- `results_v5/` — 9-model LOSO-CV, 21-slide pan-organ atlas, Dual Xenium, and CytAssist benchmarks.
- `results_v6/` — Biophysical ablations, 17-type breast cancer L–R de-bleeding, `PeakContrast`/`Moran's I`, `GSE209583` 14-slide audit, confounder-controlled mobility law, and `clinical_qc_reports/`.

---

## 3. Key Terms & Metrics

- **`MorphoKernel` (`M6`):** `morpho-deconv`'s histology-conditioned lateral diffusion kernel that modulates bleed fraction `beta_i` and edge weights `K_ij` using H&E nuclear density, optical porosity, and bare-glass spots.
- **Bare-glass sentinel spots (`in_tissue == 0`):** Empty capture spots outside the tissue margin on a Visium slide that act as physical sensors of lateral mRNA diffusion.
- **`counts_debled`:** Recovered somatic UMI count matrix created by reassigning diffused counts from neighbors and bare glass back to originating tissue spots while removing ambient background.
- **`SPIS` (Spatial Permeabilization Integrity Score):** Automated `0–100` slide quality-control score with clinical grades `A` (intact) through `D` (severe diffusion).
- **Gate A (`s_plat >= 0.85`) & Gate B (`strata_l1 >= 0.30`):** Unlabeled marginal checks that adapt gene biases on cross-platform data (e.g., snRNA-seq to Xenium) and attenuate organ priors under large composition shifts, while staying silent on matched Visium folds.
- **Müller (2013) HC1 Sandwich:** Misspecification-robust `float64` covariance estimator combining the analytical Fisher Hessian with MacKinnon–White HC1 score outer products to calibrate 90% HPD credible intervals.
- **`d_g` (Per-gene diffusivity):** Learned gene-level mobility parameter inside `MorphoKernel` capturing intrinsic cytoplasmic vs. nuclear diffusion differences after controlling for expression abundance and spatial clustering.
- **`MAE_27` / `JSD_27`:** Mean Absolute Error and Jensen–Shannon Divergence across 27 cell types; lower is better.
- **`PeakContrast` & `Moran's I`:** Spatial sharpness (peak-to-background ratio) and spatial autocorrelation of marker genes before vs. after somatic de-bleeding.
