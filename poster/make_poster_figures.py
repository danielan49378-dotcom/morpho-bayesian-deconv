import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(r"C:\Users\dduck\Desktop\morpho-bayesian-deconv")
OUT = REPO / "poster"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
SLATE = "#2D3748"
STEEL = "#4A6FA5"
LIGHT_STEEL = "#90A8C8"
GRAY_DARK = "#64748B"
GRAY_LIGHT = "#CBD5E1"
RED_MUTED = "#9B2C2C"
TEAL_MUTED = "#2C7A7B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 1.0,
    "text.color": "#1A202C",
    "axes.labelcolor": "#1A202C",
    "xtick.color": "#2D3748",
    "ytick.color": "#2D3748",
})

# ==============================================================================
# FIGURE 3: 12-Fold LOSO-CV MAE, 90% HPD Calibration, and 4/4 OOD Stress Wins
# ==============================================================================
df_loso = pd.read_csv(REPO / "results" / "loso_cv_slide_metrics.csv")
df_cal = pd.read_csv(REPO / "results" / "learned_calibration.csv")
df_ood = pd.read_csv(REPO / "results_stress" / "ood_stress_metrics.csv")
df_ood_cal = pd.read_csv(REPO / "results_stress" / "ood_stress_calibration.csv")

fig = plt.figure(figsize=(11.2, 6.2), dpi=300, facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.32, 1.0], hspace=0.42, wspace=0.28)

# --- Panel A: 12-Fold LOSO-CV Overall & Boundary MAE ---
axA = fig.add_subplot(gs[0, 0])
models_a = [
    ("Ext_NNLS", "NNLS"),
    ("M5_Permuted_Control", "Shuffled-H&E\nControl"),
    ("Ext_SpotClean_2Step", "SpotClean\nBaseline"),
    ("M0_Baseline", "No-Bleed\nBaseline"),
    ("M6b_Learned_GlobalKernel", "Uniform-Bleed\nBaseline"),
    ("M6_Learned_MorphoKernel", "Histology-Guided\n(Ours)"),
]
g_loso = df_loso.groupby("Model")[["MAE_27", "MAE_Boundary"]].mean()
y = np.arange(len(models_a))
h = 0.36
vals_all = [g_loso.loc[k, "MAE_27"] for k, _ in models_a]
vals_bnd = [g_loso.loc[k, "MAE_Boundary"] for k, _ in models_a]

cols_all = [GRAY_LIGHT, RED_MUTED, GRAY_DARK, GRAY_DARK, STEEL, NAVY]
cols_bnd = ["#E2E8F0", "#D69E9E", "#94A3B8", "#94A3B8", LIGHT_STEEL, "#3B6998"]

axA.barh(y + h/2, vals_all, height=h, color=cols_all, label="Overall 27-Type MAE")
axA.barh(y - h/2, vals_bnd, height=h, color=cols_bnd, edgecolor="#475569", linewidth=0.4, label="Boundary MAE")

for yi, va, vb in zip(y, vals_all, vals_bnd):
    is_ours = (yi == len(models_a) - 1)
    axA.text(va + 0.0003, yi + h/2, f"{va:.4f}" + (" (-18.1%)" if is_ours else ""), va="center",
             fontsize=8.2, fontweight="bold" if is_ours else "normal", color=NAVY if is_ours else SLATE)
    axA.text(vb + 0.0003, yi - h/2, f"{vb:.4f}" + (" (-30.3%)" if is_ours else ""), va="center",
             fontsize=7.6, fontweight="bold" if is_ours else "normal", color=NAVY if is_ours else GRAY_DARK)

axA.set_yticks(y)
axA.set_yticklabels([lbl for _, lbl in models_a], fontsize=8.4)
axA.set_xlim(0, 0.0265)
axA.set_xlabel("Held-Out Mean Absolute Error (MAE; lower is better)", fontsize=8.8, fontweight="bold")
axA.set_title("A. 12-Fold LOSO-CV Accuracy (12/12 Folds Won, p = 4.88e-4)", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=6)
axA.spines["top"].set_visible(False)
axA.spines["right"].set_visible(False)
axA.grid(axis="x", linestyle="--", alpha=0.35)
axA.legend(frameon=False, fontsize=7.8, loc="upper right")

# --- Panel B: 90% HPD Interval Coverage Calibration ---
axB = fig.add_subplot(gs[0, 1])
cal_models = [
    ("M6a_Learned_NoUnmix", "No-Unmix\nVariational"),
    ("M6b_Learned_GlobalKernel", "Uniform-Bleed\nBaseline"),
    ("M6_Learned_MorphoKernel", "Histology-Guided\n(Ours)"),
]
g_cal = df_cal.groupby("Model")[["Coverage_90_All", "Coverage_90_Present"]].mean() * 100.0
xb = np.arange(len(cal_models))
w = 0.34
v_all_c = [g_cal.loc[k, "Coverage_90_All"] for k, _ in cal_models]
v_pre_c = [g_cal.loc[k, "Coverage_90_Present"] for k, _ in cal_models]

axB.bar(xb - w/2, v_all_c, width=w, color=[GRAY_DARK, STEEL, NAVY], label="All Cell Types")
axB.bar(xb + w/2, v_pre_c, width=w, color=[GRAY_LIGHT, LIGHT_STEEL, "#5A82B4"], edgecolor="#475569", linewidth=0.4, label="Present Types (>1%)")
axB.axhline(90.0, color=RED_MUTED, linestyle="--", linewidth=1.4, label="Nominal 90% Target")

for xi, va, vp in zip(xb, v_all_c, v_pre_c):
    axB.text(xi - w/2, va + 0.8, f"{va:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if xi == 2 else "normal", color=NAVY if xi == 2 else SLATE)
    axB.text(xi + w/2, vp + 0.8, f"{vp:.1f}%", ha="center", va="bottom", fontsize=7.6, color=SLATE)

axB.set_xticks(xb)
axB.set_xticklabels([lbl for _, lbl in cal_models], fontsize=8.2)
axB.set_ylim(78, 102.5)
axB.set_ylabel("Empirical 90% HPD Coverage (%)", fontsize=8.6, fontweight="bold")
axB.set_title("B. Exact Float64 HC1 Sandwich Calibration", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=6)
axB.spines["top"].set_visible(False)
axB.spines["right"].set_visible(False)
axB.grid(axis="y", linestyle="--", alpha=0.35)
axB.legend(frameon=False, fontsize=7.4, loc="upper left")

# --- Panel C: 4/4 Out-of-Distribution (OOD) Stress Test Wins (Full Bottom Row) ---
axC = fig.add_subplot(gs[1, :])
regimes = [
    ("Standard_Realistic", "Standard Realistic"),
    ("Severe_Batch_Shift", "Severe Batch Shift (2.2×)"),
    ("High_Diffusion_1.4x", "High Diffusion (1.4×)"),
    ("Missing_Ref_CellType", "Missing Reference Cell Type"),
]
ood_models = [
    ("Ext_NNLS", "NNLS", GRAY_LIGHT),
    ("Ext_SpotClean_2Step", "SpotClean Baseline", "#94A3B8"),
    ("M0_Baseline", "No-Bleed Baseline", GRAY_DARK),
    ("M6b_Learned_GlobalKernel", "Uniform-Bleed Baseline", STEEL),
    ("M6_Learned_MorphoKernel", "Histology-Guided (Ours)", NAVY),
]
g_ood = df_ood.groupby(["Regime", "Model"])["MAE_27"].mean().unstack()
g_ood_cov = df_ood_cal[df_ood_cal["Model"] == "M6_Learned_MorphoKernel"].groupby("Regime")["Coverage_90_All"].mean() * 100.0

xr = np.arange(len(regimes))
bw = 0.155
for j, (mk, mlbl, mcol) in enumerate(ood_models):
    offset = (j - 2) * bw
    vals = [g_ood.loc[rk, mk] for rk, _ in regimes]
    bars = axC.bar(xr + offset, vals, width=bw * 0.92, color=mcol, label=mlbl)
    if mk == "M6_Learned_MorphoKernel":
        for xi, rk, v in zip(xr, [r[0] for r in regimes], vals):
            cov = g_ood_cov.loc[rk]
            axC.text(xi + offset, v + 0.0004, f"{v:.4f}\n({cov:.1f}% CI)", ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold", color=NAVY)

axC.set_xticks(xr)
axC.set_xticklabels([rlbl for _, rlbl in regimes], fontsize=9.0, fontweight="bold")
axC.set_ylim(0, 0.0238)
axC.set_ylabel("Held-Out 27-Type MAE", fontsize=8.8, fontweight="bold")
axC.set_title("C. Out-of-Distribution (OOD) Stress Suite — 4/4 Wins with Zero Retuning (90.9%–92.3% Coverage)", fontsize=9.8, fontweight="bold", color=NAVY, loc="left", pad=6)
axC.spines["top"].set_visible(False)
axC.spines["right"].set_visible(False)
axC.grid(axis="y", linestyle="--", alpha=0.35)
axC.legend(frameon=False, fontsize=8.0, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))

out_fig3 = OUT / "fig3_benchmarks_calibration_ood.png"
fig.savefig(out_fig3, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_fig3}")

# ==============================================================================
# FIGURE 4: Biological Validation — Real Mouse Brain Cascade, 70 Unseen Genes, 5xFAD DAM
# ==============================================================================
SPATIAL = REPO / "data" / "V1_Mouse_Brain_Sagittal_Anterior" / "spatial"
DECONV_CSV = REPO / "results_visium_demo" / "V1_Mouse_Brain_Sagittal_Anterior_deconvolution.csv"
GENES_CSV = REPO / "results_visium_demo" / "real_visium_heldout_gene_benchmark.csv"

img_bgr = cv2.imread(str(SPATIAL / "tissue_hires_image.png"))
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
sf = json.loads((SPATIAL / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
pos = pd.read_csv(SPATIAL / "tissue_positions_list.csv", header=None,
                  names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
pos["x"] = pos["pxl_col"] * sf
pos["y"] = pos["pxl_row"] * sf
dec = pd.read_csv(DECONV_CSV, index_col=0)
m_vis = pos.merge(dec, left_on="barcode", right_index=True, how="inner")

pad = 45
x0, x1 = max(0, int(m_vis["x"].min() - pad)), min(img_rgb.shape[1], int(m_vis["x"].max() + pad))
y0, y1 = max(0, int(m_vis["y"].min() - pad)), min(img_rgb.shape[0], int(m_vis["y"].max() + pad))
crop = img_rgb[y0:y1, x0:x1]
gray_bg = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
light_bg = np.stack([0.32 * gray_bg + 255 * 0.68] * 3, axis=-1).astype(np.uint8)

fig2 = plt.figure(figsize=(11.2, 6.2), dpi=300, facecolor="white")
gs2 = fig2.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.0, 1.0], hspace=0.40, wspace=0.46)

# --- Panel A1 (Top-Left): Unsupervised Cortical Layer Cascade on Real Mouse Brain ---
ax1 = fig2.add_subplot(gs2[0, 0])
ax1.imshow(light_bg)
layers = [
    ("L2/3 IT", "L2/3 Cortex (78.7%)", "#1B365D"),
    ("L5 IT", "L5 Cortex (72.6%)", "#3B82F6"),
    ("L6 CT", "L6 Cortex (80.8%)", "#0D9488"),
    ("Oligo", "White Matter (97.6%)", "#D97706"),
    ("VLMC", "Pial Meninges (97.0%)", "#9B2C2C"),
]
# Assign each spot to its dominant anatomical layer if proportion > 0.22
dom_cols = ["L2/3 IT", "L5 IT", "L6 CT", "Oligo", "VLMC"]
sub_mat = m_vis[dom_cols].to_numpy()
top_idx = np.argmax(sub_mat, axis=1)
top_val = np.max(sub_mat, axis=1)
for idx_l, (col_name, lbl, hex_c) in enumerate(layers):
    mask = (top_idx == idx_l) & (top_val >= 0.22)
    ax1.scatter(m_vis.loc[mask, "x"] - x0, m_vis.loc[mask, "y"] - y0,
                s=7.5, c=hex_c, alpha=0.90, linewidths=0, label=lbl)
ax1.set_title("A. Real Mouse Brain Cortical Cascade (2,695 Spots)", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=5)
ax1.set_xticks([])
ax1.set_yticks([])
ax1.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", markerscale=1.6)

# --- Panel A2 (Top-Right): Real Glass-Supervised Edge Bleed Map (1.38x at Margins) ---
ax2 = fig2.add_subplot(gs2[0, 1])
ax2.imshow(light_bg)
sc = ax2.scatter(m_vis["x"] - x0, m_vis["y"] - y0, c=m_vis["beta_hat"], cmap="YlGnBu", s=7.5, alpha=0.92,
                 linewidths=0, vmin=np.percentile(m_vis["beta_hat"], 2), vmax=np.percentile(m_vis["beta_hat"], 99))
cb = fig2.colorbar(sc, ax=ax2, fraction=0.044, pad=0.025)
cb.ax.tick_params(labelsize=7.4)
cb.set_label("Inferred Bleed Rate (β̂)", fontsize=8.0, fontweight="bold")
ax2.set_title("B. Inferred Bleed β̂ (λ̂ = 70.0 μm, 1.38× at Edges)", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=5)
ax2.set_xticks([])
ax2.set_yticks([])

# --- Panel C (Bottom-Left): 70 Unseen-Gene Prediction on Real Mouse Brain ---
ax3 = fig2.add_subplot(gs2[1, 0])
df_g = pd.read_csv(GENES_CSV).set_index("Model")
g_order = [
    ("Ext_NNLS", "NNLS"),
    ("Ext_SpotClean_2Step", "SpotClean Baseline"),
    ("M0_Baseline", "No-Bleed Baseline"),
    ("M6a_Learned_NoUnmix", "No-Unmix Variational"),
    ("M6b_Learned_GlobalKernel", "Uniform-Bleed Baseline"),
    ("M6_Learned_MorphoKernel", "Histology-Guided (Ours)"),
]
yg = np.arange(len(g_order))
vg = [df_g.loc[k, "Median_Gene_Pearson_r"] for k, _ in g_order]
ax3.barh(yg, vg, height=0.62, color=[GRAY_LIGHT, "#94A3B8", GRAY_DARK, GRAY_DARK, STEEL, NAVY])
for yi, v in enumerate(vg):
    is_ours = (yi == len(g_order) - 1)
    tag = " (+22.8%)" if is_ours else ""
    ax3.text(v + 0.002, yi, f"{v:.4f}{tag}", va="center", fontsize=8.0,
             fontweight="bold" if is_ours else "normal", color=NAVY if is_ours else SLATE)
ax3.set_yticks(yg)
ax3.set_yticklabels([lbl for _, lbl in g_order], fontsize=8.2)
ax3.set_xlim(0.11, 0.242)
ax3.set_xlabel("Median Pearson r Across 70 Unseen Genes", fontsize=8.5, fontweight="bold")
ax3.set_title("C. Real Tissue 80/20 Unseen-Gene Prediction", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=5)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.grid(axis="x", linestyle="--", alpha=0.35)

# --- Panel D (Bottom-Right): 5xFAD Alzheimer's DAM Plaque Error Reduction ---
ax4 = fig2.add_subplot(gs2[1, 1])
dam_order = [
    ("Ext_NNLS", "NNLS"),
    ("M5_Permuted_Control", "Shuffled-H&E Control"),
    ("Ext_SpotClean_2Step", "SpotClean Baseline"),
    ("M0_Baseline", "No-Bleed Baseline"),
    ("M6b_Learned_GlobalKernel", "Uniform-Bleed Baseline"),
    ("M6_Learned_MorphoKernel", "Histology-Guided (Ours)"),
]
g_dam = df_loso.groupby("Model")["MAE_DAM"].mean()
yd = np.arange(len(dam_order))
vd = [g_dam.loc[k] for k, _ in dam_order]
ax4.barh(yd, vd, height=0.62, color=[GRAY_LIGHT, RED_MUTED, "#94A3B8", GRAY_DARK, STEEL, NAVY])
for yi, v in enumerate(vd):
    is_ours = (yi == len(dam_order) - 1)
    tag = " (-32.0%)" if is_ours else ""
    ax4.text(v + 0.0005, yi, f"{v:.4f}{tag}", va="center", fontsize=8.0,
             fontweight="bold" if is_ours else "normal", color=NAVY if is_ours else SLATE)
ax4.set_yticks(yd)
ax4.set_yticklabels([lbl for _, lbl in dam_order], fontsize=8.2)
ax4.set_xlim(0, 0.044)
ax4.set_xlabel("5xFAD Plaque Microglia (DAM) MAE (lower is better)", fontsize=8.5, fontweight="bold")
ax4.set_title("D. 5xFAD Alzheimer's Plaque Recovery (ρ = 0.658)", fontsize=9.6, fontweight="bold", color=NAVY, loc="left", pad=5)
ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)
ax4.grid(axis="x", linestyle="--", alpha=0.35)

out_fig4 = OUT / "fig4_biological_validation.png"
fig2.savefig(out_fig4, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig2)
print(f"Saved {out_fig4}")
