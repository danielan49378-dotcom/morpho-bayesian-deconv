# morpho-deconv

Histology-guided Bayesian deconvolution and lateral mRNA bleed correction for spatial transcriptomics (10x Visium, CytAssist, and Visium HD).

`morpho-deconv` models lateral transcript diffusion across tissue capture spots and bare-glass border spots using H&E nuclear density and Beer-Lambert optical porosity. It jointly infers cell-type proportions, recovers diffused UMI counts back to originating spots (`counts_debled`), computes 90% credible intervals using a float64 Müller (2013) HC1 sandwich covariance, and outputs a slide-level Spatial Permeabilization Integrity Score (SPIS).

For full methods and multi-cohort results, see the manuscript in [paper/morpho_deconv_paper_v6.md](paper/morpho_deconv_paper_v6.md) ([PDF](paper/morpho_deconv_paper_v6.pdf), [LaTeX](paper/morpho_deconv_paper.tex)).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```

## Usage

```bash
morpho-deconv run-visium \
  --visium-dir /path/to/spaceranger_outs \
  --ref-h5ad /path/to/reference.h5ad \
  --celltype-col cell_type \
  --out-dir outputs/sample_01 \
  --slide-id Sample_01
```

Outputs include `Sample_01_deconvolved.h5ad` (with `layers["counts_debled"]`, `obsm["cell_type_proportions"]`, `obsm["hpd_low"]`, `obsm["hpd_high"]`, and `obs["spis_beta"]`) plus `Sample_01_clinical_qc.json` and `Sample_01_clinical_qc_report.md`.

## Repository Structure

- `src/morpho_deconv/` — Core PyTorch/OpenCV package (`learned.py`, `debleed.py`, `vision.py`, `graphs.py`, `baselines.py`, `cli.py`).
- `tests/` — Automated verification tests (`13/13` passing).
- `scripts/` — Benchmark and validation scripts for all datasets.
- `results/`, `results_stress/`, `results_visium_demo/`, `results_v5/`, `results_v6/` — CSV metrics and summary plots.
- `paper/` — Manuscript Markdown, PDF, LaTeX source, and figure-generation script (`paper/generate_paper_figures.py`).

## Key Benchmarks (`v6.0.0`)

| Benchmark | Result |
| :--- | :--- |
| 9-model LOSO-CV (`n = 12` folds) | `MAE_27 = 0.0105`, `JSD = 0.0290`, `12/12` paired wins (`p = 4.88e-4`) |
| 6-slide real Visium ablation | `Full_M6` unseen glass `r = 0.4445` vs. `UniformBleed = 0.3776` vs. `ClosedBoundary = 0.0000` |
| 21-slide pan-organ atlas | `68,054` tissue + `11,927` glass spots; `+7.17%` unseen glass `r` over global kernel (`p = 0.0103`) |
| 20-slide transcript mobility law | Naive ratios collapse (`p = 0.316`); inverse-solved `d_g` retains cytoplasmic signal (`rho = +0.3911`, `p = 8.14e-4`) |
| 17-type Human Breast Visium | `0.6531` unseen glass `r`; cuts phantom `SPP1-CD44` by `6.35%`; `PeakContrast` gain (`p = 5.21e-13`) |
| `GSE209583` 14-slide 5xFAD audit | Verified genotype/depth stratification; `5xFAD` vs `WT` DAM `p = 0.0230` |
| Visium HD scaling (`100k` bins) | `24.09 s` runtime, `736.5 MB` peak RAM (`414x` reduction vs. dense tensors) |

## License

MIT
