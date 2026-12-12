# Clinical Spatial Permeabilization QC Report: `Human_Breast_FFPE`

- **Genotype / Specimen:** `Human_Breast_FFPE`
- **SPIS Integrity Score:** **53.8 / 100** — **C (Moderate Lateral Bleed - Debleeding Recommended)**
- **Recommended Action:** ALERT — Elevated lateral permeabilization bleed; mandatory somatic UMI de-bleeding prior to crosstalk calling.
- **Capture Footprint:** `2,518` tissue spots | `752` bare-glass sentinel spots | `40,998,526` raw tissue UMIs
- **Bleed Physics:** median $\hat{\beta} = 0.156$ (P95 `0.235`), characteristic length $\hat{\lambda} = 70.0\,\mu\text{m}$, `10.2%` high-bleed spots ($\hat{\beta} > 0.20$)
- **H&E Stain Porosity:** mean $\varepsilon = 0.700$ (IQR `0.060`)
- **Somatic De-bleeding Accounting:** `2,563,068` bare-glass UMIs recovered back to originating somas; `1,234,990` ambient UMIs removed

## Top Boundary Phantom Crosstalk Alerts

| Ligand–Receptor | Compartment | Boundary Phantom Reduction | Niche Fold (De-bled) |
| :--- | :--- | :---: | :---: |
| `SPP1–CD44` | `Tumor_Macrophage_Niche` | `+4.6%` | `1.30x` |
| `SPP1–ITGAV` | `Tumor_Macrophage_Niche` | `+4.2%` | `1.52x` |
| `CXCL12–CXCR4` | `Boundary_Stroma_Immune` | `+4.1%` | `1.37x` |
| `VEGFA–FLT1` | `Boundary_Vascular_Tumor` | `+4.0%` | `0.61x` |
| `C1QA–LRP1` | `Tumor_Macrophage_Niche` | `+3.5%` | `3.08x` |
