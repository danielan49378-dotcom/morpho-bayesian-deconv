"""Generate publication-grade v6.0.0 manuscript figures and STIX equation SVGs directly from repo CSVs."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
EQ_DIR = PAPER_DIR / "equations"
FIG_DIR.mkdir(parents=True, exist_ok=True)
EQ_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1E2761"
SUBNAVY = "#2C3E75"
EMERALD = "#137333"
CRIMSON = "#C5221F"
AMBER = "#B06000"
SLATE = "#5F6368"
BLUE = "#1A73E8"
LIGHT_BG = "#F8F9FA"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#DADCE0",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#3C4043",
    "ytick.color": "#3C4043",
    "text.color": "#202124",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def copy_existing_assets() -> None:
    copies = [
        (ROOT / "docs" / "architecture_schematic.png", FIG_DIR / "fig1_architecture.png"),
        (ROOT / "results" / "spatial_slide_maps.png", FIG_DIR / "fig3_spatial_slide_maps.png"),
        (
            ROOT / "results_visium_demo" / "V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png",
            FIG_DIR / "fig5_real_mouse_brain_visium.png",
        ),
    ]
    for src, dst in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing expected source figure: {src}")
        shutil.copy2(src, dst)
        print(f"Copied {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")


def render_equations() -> None:
    plt.rcParams["mathtext.fontset"] = "stix"
    equations = {
        "eq1_diffusion.svg": (
            (10.6, 1.85),
            [
                r"$\tilde{w}_i = (1 - \beta_i) w_i + \beta_i \sum_{j \in \mathcal{N}(i)} K_{ij} w_j \quad (\mathrm{in\text{-}tissue}),\qquad \tilde{w}_k = \sum_{j \in \mathcal{N}_{\mathrm{tissue}}(k)} K^{\mathrm{off}}_{jk} \beta_j w_j \quad (\mathrm{bare\text{-}glass})$",
                r"$\beta_i = \beta_{\max}\,\sigma\!\left(b_0 + s_\beta \tanh g_\phi(h_i, \varepsilon_i)\right), \qquad K_{ij}^{(g)} = \mathrm{softmax}_{j \in \mathcal{N}(i)}\!\left(-\frac{d_{ij}}{\lambda} + \alpha_{\mathrm{gene}} d_g + 2.5\tanh f_\theta(e_{ij})\right)$",
            ],
            12.2,
        ),
        "eq2_likelihood.svg": (
            (10.6, 1.35),
            [
                r"$X_{ig} \sim \mathrm{NegBin}(\mu_{ig}, \alpha_g), \quad \mu_{ig} = \exp(v_i)\!\left((\widetilde{W} R_{\mathrm{eff}})_{ig} + \exp(\log b_g)\right), \quad R_{\mathrm{eff},cg} = R_{\mathrm{obs},cg}\exp(\gamma_g)$",
                r"$\log t_s \sim \mathcal{N}(\log \tilde{n}_s,\, \sigma_n^2), \qquad f_s \sim \mathrm{Dirichlet}\!\left(\kappa \cdot (p_s S_{\mathrm{mask}}^\top C)\right)$",
            ],
            11.8,
        ),
        "eq3_eb_gates.svg": (
            (10.6, 1.35),
            [
                r"$\mathrm{Gate\ A\ (Cross\text{-}Platform):}\quad s_{\mathrm{plat}} = \mathrm{std}\!\left(\log_2 \frac{\bar{X}_{\mathrm{tissue}} + 1}{\bar{R}_{\mathrm{ref}} + 1}\right) \geq 0.85 \;\Rightarrow\; \gamma_g \sim \mathcal{N}(\hat{\gamma}_{g,\mathrm{anchor}},\, 0.65^2)$",
                r"$\mathrm{Gate\ B\ (Pan\text{-}Organ):}\quad \Delta_{\mathrm{strata}} = \|\hat{\pi}_{\mathrm{slide}}^{\mathrm{NNLS}} - \bar{\pi}_{\mathrm{train}}\|_1 \geq 0.30 \;\Rightarrow\; \mathrm{Empirical\ Bayes\ Image\ Prior\ Attenuation}$",
            ],
            11.5,
        ),
        "eq4_hc1_sandwich.svg": (
            (10.6, 1.35),
            [
                r"$g_{sg} = \frac{x_{sg}}{\mu_{sg}} - \frac{x_{sg} + \alpha_g}{\mu_{sg} + \alpha_g}, \qquad m_{sg} = \max\!\left(\frac{G}{G - C - 1}\,g_{sg}^2,\;\frac{\alpha_g}{\mu_{sg}(\alpha_g + \mu_{sg})}\right)$",
                r"$\Sigma_{\mathrm{full},s} = H_{\mathrm{full},s}^{-1}\!\left(J_{\mathrm{NB},s}(m_s) + H_{\mathrm{prior},s}\right) H_{\mathrm{full},s}^{-1}, \qquad \Sigma_{uu,s} = (\Sigma_{\mathrm{full},s})_{1:C,\,1:C} \in \mathbb{R}^{C \times C}\ \ (\mathrm{float64})$",
            ],
            12.0,
        ),
    }
    for fname, (figsize, lines, fsz) in equations.items():
        fig = plt.figure(figsize=figsize)
        fig.patch.set_alpha(0.0)
        n = len(lines)
        for idx, line in enumerate(lines):
            y = 0.72 if (n == 2 and idx == 0) else 0.28
            fig.text(0.5, y, line, ha="center", va="center", fontsize=fsz, color="#000000")
        out = EQ_DIR / fname
        fig.savefig(out, format="svg", transparent=True, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        print(f"Rendered {out.relative_to(ROOT)}")


def style_panel_title(ax, letter: str, title: str) -> None:
    ax.set_title(f"{letter}.  {title}", loc="left", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)


def make_fig2() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), gridspec_kw={"wspace": 0.34})

    # Panel A: 9-Model LOSO-CV
    df_loso = pd.read_csv(ROOT / "results_v5" / "expanded_baselines_loso_metrics.csv")
    order_a = [
        ("Ext_Tangram_KL", "Tangram"),
        ("Ext_NNLS", "NNLS"),
        ("Ext_RCTD_PoissonLN", "RCTD"),
        ("Ext_Cell2loc_NB", "Cell2loc"),
        ("Ext_SpotClean_2Step", "SpotClean"),
        ("M0_Baseline", "M0 Base"),
        ("M6a_Learned_NoUnmix", "M6a NoUnmix"),
        ("M6b_Learned_GlobalKernel", "M6b Global"),
        ("M6_Learned_MorphoKernel", "M6 Morpho"),
    ]
    grp = df_loso.groupby("Model")[["MAE_27", "MAE_Boundary", "MAE_DAM"]].mean()
    y = np.arange(len(order_a))
    h = 0.26
    vals_27 = [grp.loc[m, "MAE_27"] for m, _ in order_a]
    vals_bnd = [grp.loc[m, "MAE_Boundary"] for m, _ in order_a]
    vals_dam = [grp.loc[m, "MAE_DAM"] for m, _ in order_a]
    ax = axes[0]
    ax.barh(y + h, vals_27, height=h, color=NAVY, label="27-Type MAE", alpha=0.92)
    ax.barh(y, vals_bnd, height=h, color=BLUE, label="Boundary MAE", alpha=0.85)
    ax.barh(y - h, vals_dam, height=h, color=CRIMSON, label="5xFAD DAM MAE", alpha=0.82)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in order_a], fontsize=8.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(EMERALD)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Held-Out MAE (12 LOSO Folds)", fontsize=8.5)
    ax.set_xlim(0, 0.047)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DADCE0", fontsize=7.2, loc="center right", bbox_to_anchor=(0.99, 0.56))
    ax.annotate(
        "M6: 0.0105 / 0.0107 / 0.0136\n12/12 wins (q=5.04e-4)",
        xy=(0.014, 8),
        xytext=(0.0185, 7.85),
        fontsize=7.3,
        fontweight="bold",
        color=EMERALD,
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0),
    )
    style_panel_title(ax, "A", "9-Model LOSO-CV (n=12 Folds)")

    # Panel B: Mechanistic Ablation on 6 Real Visium Slides
    df_abl = pd.read_csv(ROOT / "results_v6" / "biophysical_ablation_real_visium.csv")
    order_b = [
        ("Full_M6", "Full M6"),
        ("M6_NoGeneMobility", "No Gene d_g"),
        ("M6_NoStainPhysics", "No Stain Physics"),
        ("M6b_UniformBleed", "Uniform Bleed"),
        ("M6_ClosedBoundary", "Closed Boundary"),
        ("M6a_NoUnmix", "No Unmix (β=0)"),
    ]
    g_abl = df_abl.groupby("Variant")["Unseen_Glass_LogUMI_Pearson_r"].mean()
    colors_b = [EMERALD, BLUE, AMBER, "#E37400", CRIMSON, "#9AA0A6"]
    xb = np.arange(len(order_b))
    yb = [g_abl.loc[k] for k, _ in order_b]
    ax = axes[1]
    bars = ax.bar(xb, yb, width=0.58, color=colors_b, edgecolor="none", alpha=0.92)
    for rect, val in zip(bars, yb):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.012,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold" if val > 0.44 else "normal",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in order_b], fontsize=7.6, rotation=24, ha="right")
    ax.set_ylabel("Unseen Bare-Glass Log-UMI r", fontsize=8.5)
    ax.set_ylim(0, 0.53)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    style_panel_title(ax, "B", "Biophysical Ablation (6 Real Slides)")

    # Panel C: OOD Stress Regimes
    df_ood = pd.read_csv(ROOT / "results_stress" / "ood_stress_metrics.csv")
    df_cov = pd.read_csv(ROOT / "results_stress" / "ood_stress_calibration.csv")
    piv = df_ood.pivot_table(index="Regime", columns="Model", values="MAE_27", aggfunc="mean")
    cov = df_cov[df_cov["Model"] == "M6_Learned_MorphoKernel"].groupby("Regime")["Coverage_90_All"].mean()
    regimes = [
        ("Standard_Realistic", "Standard"),
        ("Severe_Batch_Shift", "Batch 2.2x"),
        ("High_Diffusion_1.4x", "Diff 1.4x"),
        ("Missing_Ref_CellType", "Miss Ref"),
    ]
    models_c = [
        ("Ext_NNLS", "NNLS", "#9AA0A6", "o"),
        ("Ext_SpotClean_2Step", "SpotClean", AMBER, "s"),
        ("M0_Baseline", "M0", SLATE, "^"),
        ("M4_Morpho_Bayesian", "M4", BLUE, "D"),
        ("M6b_Learned_GlobalKernel", "M6b", "#00897B", "v"),
        ("M6_Learned_MorphoKernel", "M6 Morpho", EMERALD, "P"),
    ]
    xc = np.arange(len(regimes))
    ax = axes[2]
    for col, lbl, colr, mkr in models_c:
        yc = [piv.loc[r, col] for r, _ in regimes]
        lw = 2.3 if col == "M6_Learned_MorphoKernel" else 1.3
        ms = 7.0 if col == "M6_Learned_MorphoKernel" else 4.8
        ax.plot(xc, yc, marker=mkr, linewidth=lw, markersize=ms, color=colr, label=lbl)
    for i, (r_key, _) in enumerate(regimes):
        m6_val = piv.loc[r_key, "M6_Learned_MorphoKernel"]
        ax.text(i, m6_val - 0.0012, f"{cov.loc[r_key]*100:.1f}%", ha="center", va="top", fontsize=7.1, color=EMERALD, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.0)
    ax.set_ylabel("Held-Out 27-Type MAE", fontsize=8.5)
    ax.set_ylim(0.0075, 0.0225)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=7.0, ncol=2, loc="upper right")
    style_panel_title(ax, "C", "4-Regime OOD Stress & 90% HPD Cov")

    fig.savefig(FIG_DIR / "fig2_loso_ablation_ood.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig2_loso_ablation_ood.png")


def make_fig4() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), gridspec_kw={"wspace": 0.34})

    # Panel A: 21-slide Atlas M6 vs M6b unseen bare-glass r
    pa = pd.read_csv(ROOT / "results_v5" / "pan_organ_21slide_atlas_summary.csv")
    pt = pd.read_csv(ROOT / "results_v5" / "pan_organ_21slide_glass_bleed_paired_tests.csv").iloc[0]
    ax = axes[0]
    ff = pa[pa["Chemistry"] == "Fresh_Frozen"]
    ffpe = pa[pa["Chemistry"] == "FFPE"]
    ax.scatter(ff["M6b_Unseen_Glass_r"], ff["M6_Unseen_Glass_r"], s=46, color=BLUE, edgecolor="white", linewidth=0.6, label=f"Fresh-Frozen (n={len(ff)})", zorder=3)
    ax.scatter(ffpe["M6b_Unseen_Glass_r"], ffpe["M6_Unseen_Glass_r"], s=52, marker="D", color=CRIMSON, edgecolor="white", linewidth=0.6, label=f"FFPE (n={len(ffpe)})", zorder=4)
    lims = [0.0, 0.85]
    ax.plot(lims, lims, "--", color=SLATE, linewidth=1.0, zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("M6b Global Kernel Glass Log-UMI r", fontsize=8.5)
    ax.set_ylabel("M6 MorphoKernel Glass Log-UMI r", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax.text(
        0.04,
        0.79,
        f"M6={pt['M6_Mean_Glass_r']:.4f} vs M6b={pt['M6b_Mean_Glass_r']:.4f}\n+{pt['Rel_Gain_Pct']:.2f}% (p={pt['Wilcoxon_one_sided_p']:.4f})",
        fontsize=7.6,
        fontweight="bold",
        color=NAVY,
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT_BG, ec="#DADCE0"),
    )
    style_panel_title(ax, "A", "21-Slide Atlas: 68k Tissue + 11.9k Glass")

    # Panel B: Confounder-controlled mobility law
    law = pd.read_csv(ROOT / "results_v6" / "transcript_mobility_confounder_controlled_law.csv")
    labels_b = [
        "All 20 Slides\n(n=1,030)",
        "Fresh-Frozen\n(n=678)",
        "FFPE\n(n=352)",
        "Inverse d_g\n(n=70)",
    ]
    rhos = law["Partial_Spearman_rho_ctrl_Expr_MoransI"].values
    pvals = law["Partial_Spearman_p"].values
    colors_b = [SLATE, BLUE, AMBER, EMERALD]
    xb = np.arange(len(labels_b))
    ax = axes[1]
    bars = ax.bar(xb, rhos, width=0.52, color=colors_b, alpha=0.92)
    ax.axhline(0, color="#202124", linewidth=0.8)
    for rect, r, p in zip(bars, rhos, pvals):
        ytxt = r + 0.014 if r >= 0 else r - 0.016
        va = "bottom" if r >= 0 else "top"
        ptxt = f"p={p:.1e}" if p < 0.005 else f"p={p:.3f}"
        ax.text(rect.get_x() + rect.get_width() / 2, ytxt, f"ρ={r:+.3f}\n({ptxt})", ha="center", va=va, fontsize=7.1, fontweight="bold" if p < 0.005 else "normal")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.4)
    ax.set_ylabel("Partial Spearman ρ (Ctrl: Expr + Moran's I)", fontsize=8.3)
    ax.set_ylim(-0.13, 0.51)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    style_panel_title(ax, "B", "Confounder-Controlled Mobility Law")

    # Panel C: FF vs FFPE & Serial Reproducibility Summary
    rep = pd.read_csv(ROOT / "results_v5" / "pan_organ_serial_replicate_reproducibility.csv")
    ax = axes[2]
    cats = ["Ant. Brain\nd_g ρ", "Post. Brain\nd_g ρ", "Ant.\nCell r", "Post.\nCell r", "Breast\nCell r"]
    vals = [
        rep.loc[0, "Learned_Mobility_Spearman_rho"],
        rep.loc[1, "Learned_Mobility_Spearman_rho"],
        rep.loc[0, "Mean_CellType_Profile_r"],
        rep.loc[1, "Mean_CellType_Profile_r"],
        rep.loc[2, "Mean_CellType_Profile_r"],
    ]
    xc = np.arange(len(cats))
    cols = [NAVY, NAVY, EMERALD, EMERALD, BLUE]
    bars = ax.bar(xc, vals, width=0.54, color=cols, alpha=0.9)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylabel("Serial Section Correlation", fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.text(0.03, 0.96, "FF vs FFPE mobility: 1.49x vs 1.41x (p=0.351)", transform=ax.transAxes, va="top", fontsize=7.3, bbox=dict(boxstyle="round,pad=0.28", fc=LIGHT_BG, ec="#DADCE0"))
    style_panel_title(ax, "C", "Serial Replicate & Chemistry Parity")

    fig.savefig(FIG_DIR / "fig4_pan_organ_mobility_law.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig4_pan_organ_mobility_law.png")


def make_fig6() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), gridspec_kw={"wspace": 0.35})

    # Panel A: Matched 17-type Breast Cancer Visium (3 bare-glass slides)
    df_b = pd.read_csv(ROOT / "results_v6" / "breast_cancer_17type_visium_benchmark.csv")
    gb = df_b.groupby("Model")[["Unseen_Glass_LogUMI_r", "Unseen_Tissue_Gene_r"]].mean()
    order = [
        ("Ext_NNLS", "NNLS"),
        ("Ext_SpotClean_2Step", "SpotClean"),
        ("M0_Baseline", "M0 Base"),
        ("Ext_Tangram_KL", "Tangram"),
        ("Ext_Cell2loc_NB", "Cell2loc"),
        ("Ext_RCTD_PoissonLN", "RCTD"),
        ("M6b_Learned_GlobalKernel", "M6b Global"),
        ("M6_Learned_MorphoKernel", "M6 Morpho"),
    ]
    y = np.arange(len(order))
    h = 0.36
    ax = axes[0]
    ax.barh(y - h / 2, [gb.loc[m, "Unseen_Glass_LogUMI_r"] for m, _ in order], height=h, color=EMERALD, label="Unseen Bare-Glass UMI r")
    ax.barh(y + h / 2, [gb.loc[m, "Unseen_Tissue_Gene_r"] for m, _ in order], height=h, color=NAVY, label="Unseen Tissue Gene r")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(EMERALD)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Pearson r (3 Bare-Glass Slides)", fontsize=8.4)
    ax.set_xlim(0, 0.80)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DADCE0", fontsize=7.2, loc="upper right")
    ax.text(0.665, 6.82, "0.6531\n(+18.8%)", fontsize=7.3, fontweight="bold", color=EMERALD, va="center")
    style_panel_title(ax, "A", "17-Type Human Breast Visium")

    # Panel B: Top Tumor-Stroma L-R Boundary Phantom Reduction
    lr = pd.read_csv(ROOT / "results_v6" / "breast_cancer_tumor_stroma_lr_debleeding.csv")
    lr["Pair"] = lr["Ligand"] + "–" + lr["Receptor"]
    top_pairs = (
        lr.groupby("Pair")["Boundary_Phantom_Reduction_Pct"]
        .max()
        .sort_values(ascending=False)
        .head(7)
    )
    ax = axes[1]
    yp = np.arange(len(top_pairs))
    bars = ax.barh(yp, top_pairs.values, height=0.56, color=CRIMSON, alpha=0.86)
    for rect, v in zip(bars, top_pairs.values):
        ax.text(v + 0.12, rect.get_y() + rect.get_height() / 2, f"-{v:.2f}%", va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(yp)
    ax.set_yticklabels(top_pairs.index, fontsize=8.0)
    ax.set_ylim(len(top_pairs) + 1.0, -0.6)
    ax.set_xlabel("Max Boundary Phantom L–R Reduction (%)", fontsize=8.3)
    ax.set_xlim(0, 7.8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.text(0.15, 7.30, "Niches: APOE–TREM2 6.68x→7.02x\n& CD274–PDCD1 3.92x→4.35x", fontsize=6.8, va="center", bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec="#DADCE0"))
    style_panel_title(ax, "B", "Tumor–Stroma L–R De-bleeding")

    # Panel C: PeakContrast & Moran's I across n=69 marker-slide pairs
    ds = pd.read_csv(ROOT / "results_v6" / "downstream_morans_i_and_domain_sharpening.csv")
    ds["Type"] = np.where(ds["Marker"].str.contains("MoransI"), "MoransI", np.where(ds["Marker"].str.contains("PeakContrast"), "PeakContrast", "Other"))
    pc = ds[ds["Type"] == "PeakContrast"].groupby("Method")["Value"].mean()
    mi = ds[ds["Type"] == "MoransI"].groupby("Method")["Value"].mean()
    ax = axes[2]
    methods = [("Raw_SpaceRanger", "Raw", SLATE), ("MorphoDeconv_Somatic", "MorphoDeconv", EMERALD), ("SpotClean_Cleaned", "SpotClean", AMBER)]
    x = np.arange(len(methods))
    w = 0.35
    ax2 = ax.twinx()
    b1 = ax.bar(x - w / 2, [pc[m] for m, _, _ in methods], width=w, color=NAVY, alpha=0.9, label="PeakContrast (left)")
    b2 = ax2.bar(x + w / 2, [mi[m] for m, _, _ in methods], width=w, color=BLUE, alpha=0.78, label="Moran's I (right)")
    for rect, v in zip(b1, [pc[m] for m, _, _ in methods]):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", fontsize=7.2, fontweight="bold", color=NAVY)
    for rect, v in zip(b2, [mi[m] for m, _, _ in methods]):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.013, f"{v:.3f}", ha="center", fontsize=7.2, fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=8.0)
    ax.set_ylabel("Mean PeakContrast (n=69)", fontsize=8.3, color=NAVY)
    ax2.set_ylabel("Mean Moran's I (n=69)", fontsize=8.3, color=BLUE)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax.set_ylim(0, 11.4)
    ax2.set_ylim(0, 0.70)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.0, loc="upper left")
    ax.text(0.98, 0.96, "PeakContrast p=5.21e-13\n(Morpho vs Raw)", transform=ax.transAxes, fontsize=6.9, ha="right", va="top", bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec="#DADCE0"))
    style_panel_title(ax, "C", "Downstream Sharpening (6 Slides)")

    fig.savefig(FIG_DIR / "fig6_breast_downstream_biology.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig6_breast_downstream_biology.png")


def make_fig7() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5), gridspec_kw={"wspace": 0.34})

    # Panel A: GSE209583 14-Slide Transgene Forensic Audit
    fa = pd.read_csv(ROOT / "results_v6" / "gse209583_transgene_forensic_audit.csv")
    ax = axes[0]
    arm_style = {
        "WT_Naive_Confirmed": ("WT Naive (n=2)", BLUE, "o"),
        "5xFAD_Untreated": ("5xFAD Ctrl (n=4)", CRIMSON, "s"),
        "5xFAD_Vehicle_GeneticallyVerified": ("GEO 'WT' Vehicle = 5xFAD (n=2)", AMBER, "^"),
        "5xFAD_hNSC_Therapy": ("hNSC Therapy (n=6)", EMERALD, "D"),
    }
    for arm, (lbl, col, mkr) in arm_style.items():
        sub = fa[fa["Genetically_Verified_Arm"] == arm]
        sizes = np.clip(sub["Median_UMI_per_Spot"].values / 85.0, 22, 135)
        ax.scatter(sub["Thy1_Mean_CPM"], sub["Cst7_Pct_Pos_Spots"], s=sizes, color=col, marker=mkr, edgecolor="white", linewidth=0.7, alpha=0.92, label=lbl, zorder=4)
    low_depth = fa[fa["Median_UMI_per_Spot"] < 1000]
    ax.scatter(low_depth["Thy1_Mean_CPM"], low_depth["Cst7_Pct_Pos_Spots"], s=145, facecolors="none", edgecolors="#202124", linewidths=1.2, linestyle="--", zorder=5, label="Low Depth (<1k UMI/spot)")
    ax.annotate("GSM6380084/85\n(36.8–38.1% Cst7+)", xy=(22.4, 38.0), xytext=(17.6, 29.2), fontsize=7.1, fontweight="bold", color=AMBER, arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0))
    ax.annotate("Confirmed WT\n(0.17% Cst7+)", xy=(5.5, 0.3), xytext=(6.2, 10.5), fontsize=7.1, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax.set_xlabel("Transgene Promoter Thy1 Mean CPM", fontsize=8.4)
    ax.set_ylabel("DAM Marker Cst7+ Spots (%)", fontsize=8.4)
    ax.set_xlim(4.0, 26.2)
    ax.set_ylim(-2.0, 46.0)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DADCE0", fontsize=6.5, loc="upper left")
    style_panel_title(ax, "A", "GSE209583 14-Slide Transgene Audit")

    # Panel B: Dual Xenium Cross-Platform Benchmark
    mx = pd.read_csv(ROOT / "results_v5" / "mouse_xenium_8model_benchmark.csv").groupby("Model")["MAE_18_MouseBrain"].mean()
    bx = pd.read_csv(ROOT / "results_v5" / "human_breast_xenium_8model_benchmark.csv").groupby("Model")["MAE_17_HumanBreast"].mean()
    models_x = [
        ("M6_Learned_MorphoKernel", "M6 Morpho"),
        ("Ext_RCTD_PoissonLN", "RCTD"),
        ("Ext_Cell2loc_NB", "Cell2loc"),
        ("Ext_SpotClean_2Step", "SpotClean"),
        ("M0_Baseline", "M0 Base"),
        ("Ext_Tangram_KL", "Tangram"),
        ("Ext_NNLS", "NNLS"),
    ]
    yx = np.arange(len(models_x))
    h = 0.36
    ax = axes[1]
    ax.barh(yx - h / 2, [mx.loc[m] for m, _ in models_x], height=h, color=NAVY, label="Mouse Brain Xenium (120.5k)")
    ax.barh(yx + h / 2, [bx.loc[m] for m, _ in models_x], height=h, color=EMERALD, label="Human Breast Xenium (158.0k)")
    ax.set_yticks(yx)
    ax.set_yticklabels([lbl for _, lbl in models_x], fontsize=8.0)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(len(models_x) - 0.3, -1.55)
    ax.set_xlabel("Cross-Platform Held-Out MAE", fontsize=8.4)
    ax.set_xlim(0, 0.075)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DADCE0", fontsize=7.0, loc="upper center")
    style_panel_title(ax, "B", "Dual Single-Cell Xenium (278k Cells)")

    # Panel C: Visium HD Memory & Speed Scaling
    hd = pd.read_csv(ROOT / "results" / "visium_hd_scalability_benchmark.csv")
    ax = axes[2]
    ax.loglog(hd["n_bins"], hd["v3_dense_4mat_ram_mb"] / 1024.0, "o--", color=CRIMSON, linewidth=1.8, markersize=5.5, label="Dense Tensor (305.2 GB @100k)")
    ax.loglog(hd["n_bins"], hd["sparse_peak_ram_mb"] / 1024.0, "s-", color=EMERALD, linewidth=2.2, markersize=6.0, label="Matrix-Free COO (0.72 GB @100k)")
    ax2 = ax.twinx()
    ax2.loglog(hd["n_bins"], hd["total_sec"], "^:", color=NAVY, linewidth=1.6, markersize=5.5, label="Runtime (24.09 s @100k)")
    ax.set_xlabel("Capture Bins (Visium HD Scale)", fontsize=8.4)
    ax.set_ylabel("Peak Memory (GB)", fontsize=8.3, color=EMERALD)
    ax2.set_ylabel("Total Wall Runtime (s)", fontsize=8.3, color=NAVY)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=6.9, loc="upper left")
    ax.annotate("414x RAM\nreduction", xy=(96000, 0.72), xytext=(15000, 0.045), fontsize=7.5, fontweight="bold", color=EMERALD, arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0))
    style_panel_title(ax, "C", "Visium HD Matrix-Free Scaling")

    fig.savefig(FIG_DIR / "fig7_5xfad_xenium_hd_qc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig7_5xfad_xenium_hd_qc.png")


if __name__ == "__main__":
    copy_existing_assets()
    render_equations()
    make_fig2()
    make_fig4()
    make_fig6()
    make_fig7()
    print("All paper figures and equations generated cleanly.")
