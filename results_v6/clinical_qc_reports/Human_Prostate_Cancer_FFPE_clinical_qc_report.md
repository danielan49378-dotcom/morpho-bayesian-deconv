# Clinical Spatial Permeabilization QC Report: `Human_Prostate_Cancer_FFPE`

- **Genotype / Specimen:** `Human_Prostate_FFPE`
- **SPIS Integrity Score:** **72.2 / 100** — **B (Mild Lateral Diffusion)**
- **Recommended Action:** REVIEW — Mild lateral diffusion detected; use somatic de-bled layer (counts_debled) for boundary L-R.
- **Capture Footprint:** `4,371` tissue spots | `386` bare-glass sentinel spots | `60,642,590` raw tissue UMIs
- **Bleed Physics:** median $\hat{\beta} = 0.054$ (P95 `0.072`), characteristic length $\hat{\lambda} = 70.0\,\mu\text{m}$, `0.0%` high-bleed spots ($\hat{\beta} > 0.20$)
- **H&E Stain Porosity:** mean $\varepsilon = 0.754$ (IQR `0.057`)
- **Somatic De-bleeding Accounting:** `1,283,549` bare-glass UMIs recovered back to originating somas; `2,573,157` ambient UMIs removed

## Top Boundary Phantom Crosstalk Alerts

| Ligand–Receptor | Compartment | Boundary Phantom Reduction | Niche Fold (De-bled) |
| :--- | :--- | :---: | :---: |
| `FN1–ITGB1` | `Boundary_Stroma_Tumor` | `+3.6%` | `1.19x` |
| `COL1A1–ITGB1` | `Boundary_Stroma_Tumor` | `+3.2%` | `1.18x` |
| `FN1–ITGAV` | `Boundary_Stroma_Tumor` | `+2.9%` | `1.18x` |
| `COL1A2–ITGB1` | `Boundary_Stroma_Tumor` | `+2.9%` | `1.15x` |
| `MIF–CD74` | `Tumor_Macrophage_Niche` | `+2.7%` | `1.21x` |
