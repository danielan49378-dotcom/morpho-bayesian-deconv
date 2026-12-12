#!/usr/bin/env python3
"""Generates deployable Clinical Spatial Pathology Permeabilization QC Reports (JSON + Markdown)
for 4 representative slides: Human_GBM_FF, Human_Breast_FFPE, Human_Prostate_Cancer_FFPE, 5xFAD_Rep1_Sec1.
"""

from __future__ import annotations

from pathlib import Path
import time

import pandas as pd
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import analyze_spatial_ligand_receptor_crosstalk, generate_clinical_qc_report, reconstruct_somatic_counts
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask
from run_downstream_biology_validation import _build_breast_smask
from run_human_breast_xenium_visium_benchmark import TUMOR_LR_PAIRS
from run_pan_organ_chemistry_atlas import _build_tissue_only_compartment_reference


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    data_dir = Path("./data")
    out_dir = Path("./results_v6/clinical_qc_reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    breast_ref = pd.read_csv("./results_v5/janesick_17type_breast_ref.csv", index_col=0)
    ad_ref = pd.read_csv("./results_v5/allen_plus_dam_14slide_ref.csv", index_col=0)

    specs = [
        ("Human_GBM_FF", data_dir / "visium_human_gbm" / "outs", "Human_Brain_Glioblastoma", None, None, None),
        ("Human_Breast_FFPE", data_dir / "visium_human_breast_ffpe" / "outs", "Human_Breast_FFPE", breast_ref, _build_breast_smask(list(breast_ref.index)), TUMOR_LR_PAIRS),
        ("Human_Prostate_Cancer_FFPE", data_dir / "visium_human_prostate_ca_ffpe" / "outs", "Human_Prostate_FFPE", None, None, TUMOR_LR_PAIRS),
        ("5xFAD_Rep1_Sec1", data_dir / "gse209583_5xfad_visium" / "5xFAD_Rep1_Sec1", "5xFAD_Alzheimer", ad_ref, build_stratum_mask(list(ad_ref.index)), None),
    ]

    summary = []
    for slide_id, s_dir, geno, ref_opt, sm_opt, lr_opt in specs:
        s_raw = load_visium_spaceranger(s_dir, slide_id=slide_id, genotype=geno)
        if ref_opt is None:
            s_gset = {g for g, tot in zip(s_raw.gene_names, s_raw.counts.sum(axis=0)) if tot > 0}
            ref_df = _build_tissue_only_compartment_reference(s_raw, list(s_gset), n_comp=8, max_genes=320)
            sm = build_stratum_mask(list(ref_df.index))
        else:
            ref_df, sm = ref_opt, sm_opt
        sl, r_m, cts, sm_a, _ = align_slide_and_reference(s_raw, ref_df, sm)
        fit_project_pca([sl], None, k=min(16, sl.plip_raw.shape[1]))
        build_spatial_graphs(sl)
        cl = MorphoBayesianDeconvolver(r_m, stratum_mask=sm_a)
        cl.fit_training_priors([sl])
        st = build_slide_tensors(sl, cl.train_anchor_w[0])
        dec = LearnedDeconvolver(cl.ref_g * cl.umi_scale, sm_a, "learned", 320, 220, seed=42).fit([st])
        res = dec.infer(st, n_post=150)

        keep_e = s_raw.counts.sum(axis=0) >= 20
        g_e = [g for g, ok in zip(s_raw.gene_names, keep_e) if ok]
        deb = reconstruct_somatic_counts(dec, st, s_raw.counts[:, keep_e], s_raw.off_counts[:, keep_e])
        df_lr = analyze_spatial_ligand_receptor_crosstalk(
            sl.coords, g_e, s_raw.counts[:, keep_e], deb["counts_somatic"], sl.adj_bleed, lr_pairs=lr_opt
        )
        rep = generate_clinical_qc_report(s_raw, res, deb, lr_df=df_lr, out_dir=out_dir)
        summary.append({k: v for k, v in rep.items() if k not in ("markdown", "top_phantom_lr_alerts")})
        print(f"Generated Clinical QC Report: {slide_id} | SPIS={rep['SPIS_score']:.1f} ({rep['QC_grade']}) | GlassUMIs={rep['glass_umis_recovered']:,.0f}", flush=True)

    pd.DataFrame(summary).to_csv(out_dir / "clinical_qc_summary.csv", index=False)
    print(f"Completed 4 Clinical QC Reports in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
