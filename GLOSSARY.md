# Repository Glossary, Version History, and File Guide

A plain-English guide to the versions, files, and key terms in **morpho-deconv**.

---

## 1. Version History

| Version | Summary |
| :--- | :--- |
| **v1.0 (Prototype)** | Initial single-file prototype implementing the M0 through M5 ablation models, OpenCV nuclear segmentation, and first-pass neighbor bleed correction. |
| **v3.0.0** | Reorganized into a modular Python package (`src/morpho_deconv/`) with the unified Variational Empirical Bayes model, float64 HC1 sandwich 90% credible intervals, Visium I/O, out-of-distribution stress tests, and pytest checks. |
| **v3.1.0** | Added Stage-2c dispersion recalibration, external baselines (NNLS and SpotClean), float32 and sparse-graph speedups, GitHub Actions CI, and the Mouse Brain Visium demo. |
| **v3.1.0 (Cleanup)** | Removed unused legacy stubs, deduplicated result tables, and tightened documentation. |
| **v3.1.0 (Real Visium)** | Validated on 10x Space Ranger Mouse Brain Visium paired with the Allen/BICCN motor cortex snRNA-seq reference (18 subclasses) and added the MIT license. |
| **v5.0 Prep** | Fixed isolated-spot mass conservation, sparse `.h5ad` memory usage, Pandas 3 `in_tissue` parsing, and metric edge-case guards. |
| **v6.0.0 (Current)** | Added automatic platform and organ shift checks (Gate A and Gate B), component ablation hooks, the 21-slide pan-organ atlas, confounder-controlled transcript mobility analysis, 17-type Breast Cancer Visium and ligand-receptor de-bleeding, the 14-slide `GSE209583` 5xFAD count audit, 278k-cell Xenium transfer tests, 100k-bin Visium HD scaling, and clinical SPIS quality-control reports. |

---

## 2. File-by-File Guide

### Root Files
* `README.md`: Project overview, main benchmark results, installation, and CLI examples.
* `GLOSSARY.md`: Version history, file guide, and plain-English definitions.
* `pyproject.toml`: Package metadata, dependencies, CLI entry point (`morpho-deconv`), and pytest settings.
* `LICENSE`: MIT open-source license.
* `.gitignore`: Excludes `.venv/`, `data/`, `*.h5ad`, generated HTML intermediates, and Python cache files.

### Core Package (`src/morpho_deconv/`)
* `__init__.py`: Package exports (`__version__ = "6.0.0"`, main model, de-bleeding, and QC report helpers).
* `learned.py`: Sparse-COO two-stage Variational Empirical Bayes model (`LearnedBleedModel`), Beer-Lambert optical porosity kernel, Gate A/B shift checks, ablation hooks, and float64 HC1 sandwich covariance.
* `debleed.py`: Mass-conserving somatic count recovery (`counts_debled`), Spatial Permeabilization Integrity Score (`SPIS`), and `generate_clinical_qc_report()` (JSON and Markdown outputs).
* `baselines.py`: Leak-free Python implementations of `Ext_NNLS`, `Ext_SpotClean_2Step`, `Ext_RCTD_PoissonLN`, `Ext_Cell2loc_NB`, and `Ext_Tangram_KL`.
* `vision.py`: OpenCV HSV/Otsu nuclear segmentation (`segment_patch_nuclei`), 3-stratum mask extraction, 64-d stain texture features, and Beer-Lambert optical porosity.
* `graphs.py`: Sparse COO spatial neighbor graph builder (`build_spatial_graphs`) linking in-tissue spots and bare-glass border spots (`in_tissue == 0`).
* `io.py`: Loaders and exporters for 10x Space Ranger Visium folders and AnnData (`.h5ad`) files.
* `classical.py`: Classical ablation models (`M0_Baseline` through `M5_Permuted_Control`).
* `simulator.py`: Synthetic whole-brain cohort generator (WT and 5xFAD) with platform bias, anisotropic bleed, and OpenCV H&E patch rendering.
* `benchmark.py`: Multi-seed Leave-One-Slide-Out Cross-Validation (LOSO-CV) runner and paired statistical tests.
* `stress.py`: 4-regime out-of-distribution stress benchmark (`Standard_Realistic`, `Severe_Batch_Shift`, `High_Diffusion_1.4x`, `Missing_Ref_CellType`).
* `metrics.py`: Evaluation metrics (`MAE_27`, `JSD_27`, `MAE_Boundary`, `MAE_Interior`, `MAE_DAM`, `Coverage_90`, `evaluate_slide`).
* `plotting.py`: Diagnostic spatial map and benchmark plotting utilities.
* `types.py`: Shared dataclasses for slides, spatial graphs, and model outputs.
* `cli.py`: Command-line interface (`morpho-deconv run-visium`, `benchmark`, `stress`).

### Automated Tests (`tests/`)
* `test_scientific_validity.py`: Checks zero ground-truth leakage under NaN masking, identical train/eval diffusion weights, matched-cohort gate silence, ablation hooks, sparse mass conservation, and clinical QC output.
* `test_baselines.py`: Verifies leak-free behavior and output shapes of all external baseline models.
* `test_visium_io.py`: Verifies Space Ranger and `.h5ad` round-trip loading, sparse reference handling, and `in_tissue` parsing.

### Experiment Scripts (`scripts/`)
* `run_expanded_baselines_loso.py`: 9-model LOSO-CV benchmark (`results_v5/`).
* `run_biophysical_ablation_study.py`: Component ablation across 6 real Visium slides and 4-fold LOSO-CV (`results_v6/`).
* `run_pan_organ_chemistry_atlas.py`: 21-slide Fresh-Frozen vs. FFPE bare-glass atlas (`results_v5/`).
* `run_transcript_mobility_physics_law.py`: Confounder-controlled transcript mobility test across 20 bare-glass slides (`results_v6/`).
* `run_downstream_biology_validation.py`: 17-type Human Breast Cancer Visium benchmark, tumor-stroma L-R de-bleeding, and `PeakContrast` / `Moran's I` analysis (`results_v6/`).
* `run_gse209583_forensic_analysis.py`: 14-slide `GSE209583` 5xFAD raw-count transgene, depth-QC, mouse-level, and porosity colocalization analysis (`results_v6/`).
* `run_human_breast_xenium_visium_benchmark.py`: Dual single-cell Xenium (Mouse Brain and Human Breast) and CytAssist Breast benchmark (`results_v5/`).
* `benchmark_scalability_visium_hd.py`: Sparse-COO scaling benchmark from 500 to 100,000 Visium HD bins (`results/`).
* `generate_clinical_qc_showcase.py`: Generates showcase clinical SPIS QC reports on 4 real tissues (`results_v6/clinical_qc_reports/`).
* `fetch_visium_mouse_brain.py`, `run_multislide_visium_v4.py`, `run_xenium_and_5xfad_validation.py`, `run_full_14slide_5xfad_trial.py`: Dataset downloaders and supporting validation scripts.

### Paper and Supporting Docs (`paper/` and `docs/`)
* `paper/morpho_deconv_paper_v6.md`: GitHub-readable Markdown version of the manuscript with embedded figures.
* `paper/morpho_deconv_paper_v6.pdf`: Compiled 10-page PDF manuscript (click "View raw" or download if GitHub's inline viewer times out on large PDFs).
* `paper/morpho_deconv_paper.tex` & `paper/references.bib`: LaTeX source and BibTeX bibliography.
* `paper/generate_paper_figures.py`, `paper/build_paper_pdf.py`, `paper/build_big_docs_v6.py`: Scripts to rebuild all figures, equations, and PDFs locally.
* `paper/figures/` & `paper/equations/`: All 7 PNG figures and 4 SVG equations.
* `docs/research_executive_summary_v6.pdf`: 4-page research executive summary covering hypotheses, methods, and multi-cohort results.
* `docs/technical_reference_guide_v6.pdf`: 3-page technical reference guide covering biology, mathematical formulation, ablations, and verification.
* `docs/technical_faq_and_brief_v6.pdf`: 2-page technical FAQ, method overviews, and codebase reference map.
* `docs/*.png`: Pipeline and architecture diagrams.

### Output Directories (`results*`)
* `results/`: LOSO-CV metrics, HC1 calibration, beta recovery, and Visium HD scaling files.
* `results_stress/`: 4-regime OOD stress metrics and calibration files.
* `results_visium_demo/`: `V1_Mouse_Brain_Sagittal_Anterior` + Allen snRNA-seq deconvolution and held-out gene benchmark.
* `results_v4_validation/`: Initial 4-slide `GSE209583` 5xFAD vs. WT validation and Xenium benchmark.
* `results_v5/`: 9-model LOSO-CV, 21-slide pan-organ atlas, Dual Xenium, and CytAssist benchmarks.
* `results_v6/`: Biophysical ablations, 17-type breast cancer L-R de-bleeding, `PeakContrast` / `Moran's I`, `GSE209583` 14-slide audit, confounder-controlled mobility law, and `clinical_qc_reports/`.

---

## 3. Key Terms & Metrics

* **`MorphoKernel` (`M6`):** Histology-conditioned lateral diffusion kernel that models bleed fraction `beta_i` and edge weights `K_ij` from H&E nuclear density, optical porosity, and bare-glass spots.
* **Bare-glass sentinel spots (`in_tissue == 0`):** Empty capture spots outside the tissue border on a Visium slide that measure how far mRNA diffused off the tissue.
* **`counts_debled`:** Recovered somatic UMI count matrix formed by reassigning diffused counts from neighbors and bare glass back to originating tissue spots while removing ambient noise.
* **`SPIS` (Spatial Permeabilization Integrity Score):** Automated 0 to 100 slide quality score with clinical grades A (intact) through D (severe diffusion).
* **Gate A (`s_plat >= 0.85`) and Gate B (`strata_l1 >= 0.30`):** Automatic checks on unlabeled slide marginals that adapt gene biases on cross-platform data and scale down organ priors under large composition shifts, while remaining inactive on matched Visium folds.
* **Müller (2013) HC1 Sandwich:** Misspecification-robust `float64` covariance estimator combining the analytical Fisher Hessian with MacKinnon-White HC1 score outer products to calibrate 90% credible intervals.
* **`d_g` (Per-gene diffusivity):** Learned gene-level mobility parameter inside `MorphoKernel` capturing intrinsic cytoplasmic vs. nuclear diffusion differences after controlling for expression level and spatial clustering.
* **`MAE_27` / `JSD_27`:** Mean Absolute Error and Jensen-Shannon Divergence across 27 cell types (lower is better).
* **`PeakContrast` and `Moran's I`:** Spatial peak-to-background sharpness and spatial autocorrelation of marker genes before vs. after somatic de-bleeding.
