# Clinical Spatial Permeabilization QC Report: `Human_GBM_FF`

- **Genotype / Specimen:** `Human_Brain_Glioblastoma`
- **SPIS Integrity Score:** **66.9 / 100** — **B (Mild Lateral Diffusion)**
- **Recommended Action:** REVIEW — Mild lateral diffusion detected; use somatic de-bled layer (counts_debled) for boundary L-R.
- **Capture Footprint:** `3,468` tissue spots | `903` bare-glass sentinel spots | `43,840,898` raw tissue UMIs
- **Bleed Physics:** median $\hat{\beta} = 0.094$ (P95 `0.115`), characteristic length $\hat{\lambda} = 70.0\,\mu\text{m}$, `0.0%` high-bleed spots ($\hat{\beta} > 0.20$)
- **H&E Stain Porosity:** mean $\varepsilon = 0.622$ (IQR `0.114`)
- **Somatic De-bleeding Accounting:** `1,774,821` bare-glass UMIs recovered back to originating somas; `4,383,098` ambient UMIs removed

## Top Boundary Phantom Crosstalk Alerts

| Ligand–Receptor | Compartment | Boundary Phantom Reduction | Niche Fold (De-bled) |
| :--- | :--- | :---: | :---: |
| `FN1–ITGAV` | `Boundary_Meningeal_Cortex` | `+10.3%` | `1.60x` |
| `FN1–ITGB1` | `Boundary_Meningeal_Cortex` | `+9.4%` | `1.66x` |
| `COL1A2–CD44` | `Boundary_Meningeal_Cortex` | `+8.8%` | `1.48x` |
| `MAG–RTN4R` | `Boundary_WhiteMatter_Neuron` | `+8.5%` | `2.93x` |
| `COL1A1–ITGB1` | `Boundary_Meningeal_Cortex` | `+7.2%` | `2.23x` |
