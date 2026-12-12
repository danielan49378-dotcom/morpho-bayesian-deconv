#!/usr/bin/env python3
"""Complete 14-Slide Real 41-Week 5xFAD Alzheimer's Therapeutic Trial (GSE209583):
  - WT / Vehicle controls (n = 4 slides: GSM6380082-085)
  - 5xFAD Untreated disease (n = 4 slides: GSM6380080-081, GSM6380092-093)
  - 5xFAD + hNSC neural stem-cell therapy (n = 6 slides: GSM6380086-091)
Quantifies Micro_DAM burden, Bayesian lfsr < 0.05 high-confidence spots, Beer-Lambert H&E plaque porosity
remodeling (Delta porosity), PIG sharpening, and plaque/boundary ligand-receptor signaling across all 3 arms.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import tarfile
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import (
    analyze_spatial_ligand_receptor_crosstalk,
    compute_permeabilization_integrity_score,
    reconstruct_somatic_counts,
)
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask
from run_xenium_and_5xfad_validation import PIG_DAM_MARKERS, build_5xfad_brain_reference

GSE209583_ALL_14 = [
    ("5xFAD_Rep1_Sec1", "5xFAD_Untreated", "GSM6380080", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380080/suppl/GSM6380080_Sample_3792-FM-S2-A.tar.gz"),
    ("5xFAD_Rep1_Sec2", "5xFAD_Untreated", "GSM6380081", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380081/suppl/GSM6380081_Sample_3792-FM-S2-B.tar.gz"),
    ("WT_Rep1_Sec1", "WT_Vehicle_Ctrl", "GSM6380082", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380082/suppl/GSM6380082_Sample_3792-FM-S2-C.tar.gz"),
    ("WT_Rep1_Sec2", "WT_Vehicle_Ctrl", "GSM6380083", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380083/suppl/GSM6380083_Sample_3792-FM-S2-D.tar.gz"),
    ("WT_Vehicle_Sec1", "WT_Vehicle_Ctrl", "GSM6380084", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380084/suppl/GSM6380084_Sample_3792-FM-S3-A.tar.gz"),
    ("WT_Vehicle_Sec2", "WT_Vehicle_Ctrl", "GSM6380085", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380085/suppl/GSM6380085_Sample_3792-FM-S3-B.tar.gz"),
    ("5xFAD_hNSC_R1_S1", "5xFAD_hNSC_Therapy", "GSM6380086", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380086/suppl/GSM6380086_Sample_3792-FM-S3-C.tar.gz"),
    ("5xFAD_hNSC_R1_S2", "5xFAD_hNSC_Therapy", "GSM6380087", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380087/suppl/GSM6380087_Sample_3792-FM-S3-D.tar.gz"),
    ("5xFAD_hNSC_R2_S1", "5xFAD_hNSC_Therapy", "GSM6380088", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380088/suppl/GSM6380088_Sample_3792-FM-S4-A.tar.gz"),
    ("5xFAD_hNSC_R2_S2", "5xFAD_hNSC_Therapy", "GSM6380089", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380089/suppl/GSM6380089_Sample_3792-FM-S4-B.tar.gz"),
    ("5xFAD_hNSC_R3_S1", "5xFAD_hNSC_Therapy", "GSM6380090", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380090/suppl/GSM6380090_Sample_3792-FM-S4-C.tar.gz"),
    ("5xFAD_hNSC_R3_S2", "5xFAD_hNSC_Therapy", "GSM6380091", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380091/suppl/GSM6380091_Sample_3792-FM-S4-D.tar.gz"),
    ("5xFAD_Rep2_Sec1", "5xFAD_Untreated", "GSM6380092", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380092/suppl/GSM6380092_Sample_3792-FM-S5-A.tar.gz"),
    ("5xFAD_Rep2_Sec3", "5xFAD_Untreated", "GSM6380093", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6380nnn/GSM6380093/suppl/GSM6380093_Sample_3792-FM-S5-B.tar.gz"),
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)


def ensure_all_14_gse209583(data_dir: Path) -> list[tuple[str, str, Path]]:
    root = data_dir / "gse209583_5xfad_visium"
    out = []
    for s_id, arm, gsm, url in GSE209583_ALL_14:
        s_dir = root / s_id
        if not (s_dir / "spatial" / "tissue_hires_image.png").exists():
            tgz = root / f"{gsm}.tar.gz"
            _download(url, tgz)
            ext = root / f"_tmp_{gsm}"
            ext.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(ext)
            sp_dirs = list(ext.rglob("spatial"))
            assert sp_dirs, f"Missing spatial/ in {tgz}"
            if s_dir.exists():
                shutil.rmtree(s_dir)
            shutil.move(str(sp_dirs[0].parent), str(s_dir))
            shutil.rmtree(ext, ignore_errors=True)
        out.append((s_id, arm, s_dir))
    return out


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    data_dir, out_dir = Path("./data"), Path("./results_v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    sn_h5ad = data_dir / "allen_snrna" / "mop_sn_tutorial.h5ad"

    samples = ensure_all_14_gse209583(data_dir)
    raw_slides = []
    for s_id, arm, s_dir in samples:
        s = load_visium_spaceranger(s_dir, slide_id=s_id, genotype=arm)
        raw_slides.append(s)
        print(f"Loaded {s_id:<20s} ({arm:<18s}): {s.coords.shape[0]:4d} spots, porosity={s.porosity.mean():.3f}", flush=True)

    shared_genes = sorted(set.intersection(*(set(s.gene_names) for s in raw_slides)))
    ref_df = build_5xfad_brain_reference(sn_h5ad, shared_genes, out_dir / "allen_plus_dam_14slide_ref.csv")
    smask = build_stratum_mask(list(ref_df.index))

    sum_rows, lr_dfs = [], []
    for s_raw in raw_slides:
        slide, ref_mat, cts, sm, _ = align_slide_and_reference(s_raw, ref_df, smask)
        fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
        build_spatial_graphs(slide)
        cl = MorphoBayesianDeconvolver(ref_mat, stratum_mask=sm)
        cl.fit_training_priors([slide])
        st = build_slide_tensors(slide, cl.train_anchor_w[0])
        dec = LearnedDeconvolver(cl.ref_g * cl.umi_scale, sm, "learned", 360, 260, seed=42).fit([st])
        res = dec.infer(st, n_post=180)

        keep_e = s_raw.counts.sum(axis=0) >= 15
        g_e = [g for g, k in zip(s_raw.gene_names, keep_e) if k]
        x_raw_e = s_raw.counts[:, keep_e]
        deb = reconstruct_somatic_counts(dec, st, x_raw_e, None)
        x_deb_e = deb["counts_somatic"]

        g_map = {g.lower(): i for i, g in enumerate(g_e)}
        p_idx = [g_map[m.lower()] for m in PIG_DAM_MARKERS if m.lower() in g_map]
        n_raw = np.log1p(x_raw_e / np.maximum(x_raw_e.sum(axis=1, keepdims=True), 1.0) * 1e4)
        n_deb = np.log1p(x_deb_e / np.maximum(x_deb_e.sum(axis=1, keepdims=True), 1.0) * 1e4)
        pig_raw = n_raw[:, p_idx].mean(axis=1)
        pig_deb = n_deb[:, p_idx].mean(axis=1)

        top_plq = pig_deb >= np.percentile(pig_deb, 90.0)
        bg_par = pig_deb <= np.percentile(pig_deb, 50.0)
        dam_c = cts.index("Micro_DAM_Plaque") if "Micro_DAM_Plaque" in cts else 0
        dam_p, dam_lfsr = res["p_mean"][:, dam_c], res["lfsr"][:, dam_c]

        c_raw = float((pig_raw[top_plq].mean() + 1e-4) / (pig_raw[bg_par].mean() + 1e-4))
        c_deb = float((pig_deb[top_plq].mean() + 1e-4) / (pig_deb[bg_par].mean() + 1e-4))
        qc = compute_permeabilization_integrity_score(slide, res)

        sum_rows.append({
            "Slide": s_raw.slide_id, "Arm": s_raw.genotype, "n_spots": int(s_raw.coords.shape[0]),
            "Mean_PIG_Score_Raw": float(pig_raw.mean()), "P95_PIG_Score_Debled": float(np.percentile(pig_deb, 95.0)),
            "Mean_DAM_Proportion": float(dam_p.mean()),
            "PlaqueNiche_DAM_Proportion": float(dam_p[top_plq].mean()),
            "HighConf_DAM_Spots_lfsr05": int((dam_lfsr < 0.05).sum()),
            "HighConf_DAM_Frac": float(np.mean(dam_lfsr < 0.05)),
            "Porosity_Mean": float(slide.porosity.mean()),
            "Porosity_PlaqueNiche": float(slide.porosity[top_plq].mean()),
            "Porosity_Background": float(slide.porosity[bg_par].mean()),
            "Delta_Plaque_Porosity": float(slide.porosity[top_plq].mean() - slide.porosity[bg_par].mean()),
            "PIG_Contrast_Raw": c_raw, "PIG_Contrast_Debled": c_deb,
            "Contrast_Sharpening_Pct": 100.0 * (c_deb - c_raw) / max(c_raw, 1e-6),
            "SPIS_Score": float(qc["SPIS_score"]),
        })

        df_lr = analyze_spatial_ligand_receptor_crosstalk(slide.coords, g_e, x_raw_e, x_deb_e, slide.adj_bleed)
        df_lr.insert(0, "Arm", s_raw.genotype)
        df_lr.insert(0, "Slide", s_raw.slide_id)
        lr_dfs.append(df_lr)
        print(f"  Done {s_raw.slide_id:<20s} | DAM_Plaque={dam_p[top_plq].mean()*100:5.1f}% | dPorosity={sum_rows[-1]['Delta_Plaque_Porosity']*100:+5.2f}% | P95_PIG={sum_rows[-1]['P95_PIG_Score_Debled']:.3f}", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "full_14slide_5xfad_trial_summary.csv", index=False)
    df_lr_all = pd.concat(lr_dfs, ignore_index=True)
    df_lr_all.to_csv(out_dir / "full_14slide_5xfad_trial_lr_signaling.csv", index=False)

    # Slide-level statistical contrasts across all 3 trial arms
    wt = df_sum[df_sum["Arm"] == "WT_Vehicle_Ctrl"]
    fad = df_sum[df_sum["Arm"] == "5xFAD_Untreated"]
    tx = df_sum[df_sum["Arm"] == "5xFAD_hNSC_Therapy"]

    arm_rows = []
    for metric in ("PlaqueNiche_DAM_Proportion", "Mean_DAM_Proportion", "HighConf_DAM_Frac", "P95_PIG_Score_Debled", "Delta_Plaque_Porosity", "Contrast_Sharpening_Pct"):
        w_v, f_v, t_v = wt[metric].to_numpy(), fad[metric].to_numpy(), tx[metric].to_numpy()
        _, p_kw = stats.kruskal(w_v, f_v, t_v)
        _, p_fw = stats.mannwhitneyu(f_v, w_v)
        _, p_tf = stats.mannwhitneyu(t_v, f_v)
        _, p_tw = stats.mannwhitneyu(t_v, w_v)
        arm_rows.append({
            "Metric": metric,
            "WT_Mean": float(w_v.mean()), "5xFAD_Untreated_Mean": float(f_v.mean()), "5xFAD_hNSC_Mean": float(t_v.mean()),
            "Kruskal_p": float(p_kw), "5xFAD_vs_WT_MW_p": float(p_fw), "hNSC_vs_5xFAD_MW_p": float(p_tf), "hNSC_vs_WT_MW_p": float(p_tw),
        })
    df_arm = pd.DataFrame(arm_rows)
    df_arm.to_csv(out_dir / "full_14slide_5xfad_trial_arm_stats.csv", index=False)

    print("\n=== FULL 14-SLIDE 41-WEEK 5xFAD TRIAL ARM COMPARISONS (GSE209583) ===")
    print(df_arm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nCompleted full 14-Slide 5xFAD Trial in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
