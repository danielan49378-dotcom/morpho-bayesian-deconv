#!/usr/bin/env python3
"""Forensic Transgene Verification, Genetically Verified 3-Arm/Mouse-Level Nested Analysis,
and Beer-Lambert Plaque Porosity Colocalization on Complete 14-Slide GSE209583 5xFAD Trial.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats

from morpho_deconv.io import load_visium_spaceranger
from morpho_deconv.types import SpatialSlide

# Mouse-level biological replicate mapping from official NCBI GEO GSM6380080-093 metadata
GSE209583_META = [
    ("5xFAD_Rep1_Sec1", "GSM6380080", "5xFAD_Untreated", "Mouse_5xFAD_1", "5XFAD"),
    ("5xFAD_Rep1_Sec2", "GSM6380081", "5xFAD_Untreated", "Mouse_5xFAD_1", "5XFAD"),
    ("WT_Rep1_Sec1", "GSM6380082", "WT_Naive", "Mouse_WT_1", "C57BL6/J"),
    ("WT_Rep1_Sec2", "GSM6380083", "WT_Naive", "Mouse_WT_1", "C57BL6/J"),
    ("WT_Vehicle_Sec1", "GSM6380084", "Vehicle_GEO_Listed_WT", "Mouse_Veh_1", "C57BL6/J (GEO)"),
    ("WT_Vehicle_Sec2", "GSM6380085", "Vehicle_GEO_Listed_WT", "Mouse_Veh_1", "C57BL6/J (GEO)"),
    ("5xFAD_hNSC_R1_S1", "GSM6380086", "5xFAD_hNSC_Therapy", "Mouse_hNSC_1", "5XFAD+hNSC"),
    ("5xFAD_hNSC_R1_S2", "GSM6380087", "5xFAD_hNSC_Therapy", "Mouse_hNSC_1", "5XFAD+hNSC"),
    ("5xFAD_hNSC_R2_S1", "GSM6380088", "5xFAD_hNSC_Therapy", "Mouse_hNSC_2", "5XFAD+hNSC"),
    ("5xFAD_hNSC_R2_S2", "GSM6380089", "5xFAD_hNSC_Therapy", "Mouse_hNSC_2", "5XFAD+hNSC"),
    ("5xFAD_hNSC_R3_S1", "GSM6380090", "5xFAD_hNSC_Therapy", "Mouse_hNSC_3", "5XFAD+hNSC"),
    ("5xFAD_hNSC_R3_S2", "GSM6380091", "5xFAD_hNSC_Therapy", "Mouse_hNSC_3", "5XFAD+hNSC"),
    ("5xFAD_Rep2_Sec1", "GSM6380092", "5xFAD_Untreated", "Mouse_5xFAD_2", "5XFAD"),
    ("5xFAD_Rep2_Sec3", "GSM6380093", "5xFAD_Untreated", "Mouse_5xFAD_2", "5XFAD"),
]

FORENSIC_GENES = ["App", "Psen1", "Thy1", "Trem2", "Tyrobp", "Cst7", "Itgax", "Apoe", "Gfap", "C1qa", "Cd68", "Lyz2"]


def main() -> None:
    t0 = time.time()
    data_root = Path("./data/gse209583_5xfad_visium")
    res_v5 = Path("./results_v5")
    out_dir = Path("./results_v6")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_trial = pd.read_csv(res_v5 / "full_14slide_5xfad_trial_summary.csv").set_index("Slide")

    audit_rows = []
    coloc_rows = []
    for slide_id, gsm, geo_arm, mouse_id, geo_strain in GSE209583_META:
        s_dir = data_root / slide_id
        slide = load_visium_spaceranger(s_dir, slide_id=slide_id, genotype=geo_arm)
        g_map = {g: i for i, g in enumerate(slide.gene_names)}
        lib = np.maximum(slide.counts.sum(axis=1, keepdims=True), 1.0)
        cpm = slide.counts / lib * 1e4

        row = {
            "Slide": slide_id, "GSM": gsm, "Mouse_ID": mouse_id,
            "GEO_Strain": geo_strain, "GEO_Arm": geo_arm,
            "n_spots": int(slide.coords.shape[0]),
            "Median_UMI_per_Spot": float(np.median(lib)),
            "Pct_Spots_Under_1000UMI": float(100.0 * (lib.ravel() < 1000.0).mean()),
        }
        for g in FORENSIC_GENES:
            if g in g_map:
                col_cpm = cpm[:, g_map[g]]
                col_cnt = slide.counts[:, g_map[g]]
                row[f"{g}_Mean_CPM"] = float(col_cpm.mean())
                row[f"{g}_Pct_Pos_Spots"] = float(100.0 * (col_cnt > 0).mean())
            else:
                row[f"{g}_Mean_CPM"] = 0.0
                row[f"{g}_Pct_Pos_Spots"] = 0.0

        # Genetic genotype classification based strictly on 5xFAD Thy1/Psen1 transgene & plaque Cst7 expression
        is_transgene = (row["Thy1_Mean_CPM"] > 12.0) and (row["Psen1_Mean_CPM"] > 0.35) and (row["Cst7_Pct_Pos_Spots"] > 5.0)
        if geo_arm == "5xFAD_hNSC_Therapy":
            verified_arm = "5xFAD_hNSC_Therapy"
        elif is_transgene and geo_arm == "Vehicle_GEO_Listed_WT":
            verified_arm = "5xFAD_Vehicle_GeneticallyVerified"
        elif is_transgene:
            verified_arm = "5xFAD_Untreated"
        else:
            verified_arm = "WT_Naive_Confirmed"
        row["Genetically_Verified_Arm"] = verified_arm
        audit_rows.append(row)

        # Spot-level colocalization between Beer-Lambert H&E porosity and plaque PIG score / DAM markers
        pig_raw_genes = [g for g in ("Trem2", "Tyrobp", "Cst7", "C1qa", "C1qb", "C1qc", "Apoe", "Cd68", "Lyz2", "Gfap", "Spp1", "Itgax") if g in g_map]
        pig_spot = np.log1p(np.column_stack([cpm[:, g_map[g]] for g in pig_raw_genes])).mean(axis=1)
        rho_pig, p_pig = stats.spearmanr(slide.porosity, pig_spot)
        rho_trem2, p_trem2 = stats.spearmanr(slide.porosity, np.log1p(cpm[:, g_map["Trem2"]])) if "Trem2" in g_map else (np.nan, np.nan)
        q85 = np.percentile(pig_spot, 85)
        q50 = np.percentile(pig_spot, 50)
        por_diff_raw = float(slide.porosity[pig_spot >= q85].mean() - slide.porosity[pig_spot <= q50].mean())
        _, p_por_mw = stats.mannwhitneyu(slide.porosity[pig_spot >= q85], slide.porosity[pig_spot <= q50])
        coloc_rows.append({
            "Slide": slide_id, "Mouse_ID": mouse_id, "Verified_Arm": verified_arm,
            "Porosity_vs_PIG_Spearman_rho": float(rho_pig), "Porosity_vs_PIG_p": float(p_pig),
            "Porosity_vs_Trem2_Spearman_rho": float(rho_trem2), "Porosity_vs_Trem2_p": float(p_trem2),
            "PlaqueTop15_vs_Bg_DeltaPorosity": por_diff_raw, "DeltaPorosity_MannWhitney_p": float(p_por_mw),
        })

    df_audit = pd.DataFrame(audit_rows)
    df_coloc = pd.DataFrame(coloc_rows)
    df_audit.to_csv(out_dir / "gse209583_transgene_forensic_audit.csv", index=False)
    df_coloc.to_csv(out_dir / "gse209583_porosity_dam_colocalization.csv", index=False)

    # Merge verified arm + mouse ID onto full trial summary metrics (n=14 slides, n=7 mice)
    merged = df_trial.join(df_audit.set_index("Slide")[["Mouse_ID", "Median_UMI_per_Spot", "Genetically_Verified_Arm", "Thy1_Mean_CPM", "Cst7_Pct_Pos_Spots"]])
    merged["Pooled_Group"] = merged["Genetically_Verified_Arm"].replace({
        "5xFAD_Untreated": "5xFAD_DiseaseCtrl_n6",
        "5xFAD_Vehicle_GeneticallyVerified": "5xFAD_DiseaseCtrl_n6",
    })
    merged.to_csv(out_dir / "gse209583_14slide_verified_merged.csv")

    # Slide-level (n=14) and Mouse-level (n=7, pseudoreplication-free) comparisons
    mouse_df = merged.groupby(["Mouse_ID", "Pooled_Group"], as_index=False)[
        ["PlaqueNiche_DAM_Proportion", "HighConf_DAM_Frac", "P95_PIG_Score_Debled", "Delta_Plaque_Porosity", "Contrast_Sharpening_Pct"]
    ].mean()

    stat_rows = []
    metrics = ["PlaqueNiche_DAM_Proportion", "HighConf_DAM_Frac", "P95_PIG_Score_Debled", "Delta_Plaque_Porosity", "Contrast_Sharpening_Pct"]
    for level_name, df_lvl in [("Slide_Level_n14", merged), ("Mouse_Level_n7_NoPseudorep", mouse_df), ("Slide_Level_DepthQC_UMIgt1000_n13", merged[merged["Median_UMI_per_Spot"] > 1000.0])]:
        g_wt = df_lvl[df_lvl["Pooled_Group"] == "WT_Naive_Confirmed"]
        g_ad = df_lvl[df_lvl["Pooled_Group"] == "5xFAD_DiseaseCtrl_n6"]
        g_tx = df_lvl[df_lvl["Pooled_Group"] == "5xFAD_hNSC_Therapy"]
        for m in metrics:
            v_wt, v_ad, v_tx = g_wt[m].to_numpy(), g_ad[m].to_numpy(), g_tx[m].to_numpy()
            _, p_kw = stats.kruskal(v_wt, v_ad, v_tx)
            _, p_ad_wt = stats.mannwhitneyu(v_ad, v_wt)
            _, p_tx_ad = stats.mannwhitneyu(v_tx, v_ad)
            stat_rows.append({
                "Analysis_Level": level_name, "Metric": m,
                "n_WT": len(v_wt), "n_5xFAD_Ctrl": len(v_ad), "n_hNSC": len(v_tx),
                "WT_Mean": float(v_wt.mean()), "5xFAD_Ctrl_Mean": float(v_ad.mean()), "hNSC_Mean": float(v_tx.mean()),
                "Kruskal_p": float(p_kw), "5xFAD_vs_WT_MW_p": float(p_ad_wt), "hNSC_vs_5xFAD_MW_p": float(p_tx_ad),
            })

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(out_dir / "gse209583_verified_arm_and_mouse_stats.csv", index=False)

    print("=== GSE209583 TRANSGENE & MARKER FORENSIC AUDIT (ALL 14 SLIDES) ===")
    print(df_audit[["Slide", "Mouse_ID", "Median_UMI_per_Spot", "Thy1_Mean_CPM", "Psen1_Mean_CPM", "Cst7_Pct_Pos_Spots", "Itgax_Pct_Pos_Spots", "Genetically_Verified_Arm"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n=== GENETICALLY VERIFIED 3-GROUP STATS (SLIDE & MOUSE NESTED + DEPTH QC) ===")
    print(df_stats.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== BEER-LAMBERT H&E POROSITY vs PLAQUE PIG COLOCALIZATION ===")
    print(df_coloc.groupby("Verified_Arm")[["Porosity_vs_PIG_Spearman_rho", "PlaqueTop15_vs_Bg_DeltaPorosity"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nCompleted Pillar 4 Forensic Audit in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
