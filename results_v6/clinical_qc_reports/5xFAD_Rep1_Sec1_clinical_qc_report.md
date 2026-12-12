# Clinical Spatial Permeabilization QC Report: `5xFAD_Rep1_Sec1`

- **Genotype / Specimen:** `5xFAD_Alzheimer`
- **SPIS Integrity Score:** **91.9 / 100** — **A (Intact Permeabilization)**
- **Recommended Action:** PASS — Tissue permeabilization intact; standard downstream deconvolution safe.
- **Capture Footprint:** `2,380` tissue spots | `0` bare-glass sentinel spots | `18,801,916` raw tissue UMIs
- **Bleed Physics:** median $\hat{\beta} = 0.022$ (P95 `0.025`), characteristic length $\hat{\lambda} = 70.0\,\mu\text{m}$, `0.0%` high-bleed spots ($\hat{\beta} > 0.20$)
- **H&E Stain Porosity:** mean $\varepsilon = 0.724$ (IQR `0.049`)
- **Somatic De-bleeding Accounting:** `0` bare-glass UMIs recovered back to originating somas; `0` ambient UMIs removed

## Top Boundary Phantom Crosstalk Alerts

| Ligand–Receptor | Compartment | Boundary Phantom Reduction | Niche Fold (De-bled) |
| :--- | :--- | :---: | :---: |
| `Sst–Sstr2` | `Regional_Neuropeptide` | `+1.5%` | `0.87x` |
| `C3–Itgam` | `AD_Plaque_NeuroImmune` | `+0.7%` | `14.97x` |
| `Spp1–Itgav` | `AD_Plaque_NeuroImmune` | `+0.7%` | `2.42x` |
| `Igf2–Igf1r` | `Boundary_Meningeal_Cortex` | `+0.6%` | `1.16x` |
| `Mgp–Bmpr2` | `Boundary_Meningeal_Cortex` | `+0.5%` | `0.88x` |
