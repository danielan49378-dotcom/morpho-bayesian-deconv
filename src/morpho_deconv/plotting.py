"""Publication-quality benchmark, calibration, spatial slide-map, and stress-test figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from morpho_deconv.types import LEARNED_MODEL_NAMES, SpatialSlide


def _short(name: str) -> str:
    return (
        name.replace("_", " ")
        .replace("Learned ", "L-")
        .replace("Morpho Bayesian", "Morpho-Bayes")
        .replace("SpotClean 2Step", "SpotClean")
    )


def save_summary_figure(df: pd.DataFrame, out_png: Path) -> None:
    agg = df.groupby("Model", sort=False).mean(numeric_only=True).reset_index()
    labels = [_short(m) for m in agg["Model"]]
    x, w = np.arange(len(labels)), 0.36

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=200)
    axes[0].bar(x - w / 2, agg["MAE_27"], w, label="27 Types MAE", color="#1f4e78")
    axes[0].bar(x + w / 2, agg["MAE_9"], w, label="9 Lineages MAE", color="#4f81bd")
    axes[0].set_title("A. Proportion Error (MAE)")
    axes[0].legend(frameon=False)

    axes[1].bar(x - w / 2, agg["MAE_Boundary"], w, label="Boundary Spots", color="#c0504d")
    axes[1].bar(x + w / 2, agg["MAE_Interior"], w, label="Interior Spots", color="#f79646")
    axes[1].set_title("B. Boundary vs. Interior MAE")
    axes[1].legend(frameon=False)

    ax2 = axes[2].twinx()
    axes[2].bar(x - w / 2, agg["MAE_Cells"], w, color="#2e75b6")
    ax2.bar(x + w / 2, agg["r_PIG"], w, color="#548235")
    axes[2].set_title("C. Cell Count MAE & PIG Correlation")
    axes[2].set_ylabel("Cell Count MAE", color="#2e75b6")
    ax2.set_ylabel("PIG Pearson r", color="#548235")
    ax2.set_ylim(0.0, 1.05)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_learned_figure(df: pd.DataFrame, calib: pd.DataFrame, spots: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=200)

    models = list(dict.fromkeys(df["Model"]))
    data = [df.loc[df["Model"] == m, "MAE_27"].values for m in models]
    axes[0].boxplot(data, showfliers=False)
    for i, d in enumerate(data):
        axes[0].scatter(
            np.full(d.size, i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, d.size),
            d, s=10, alpha=0.6, color="#1f4e78",
        )
    axes[0].set_xticks(np.arange(1, len(models) + 1))
    axes[0].set_xticklabels([_short(m) for m in models], rotation=30, ha="right", fontsize=8)
    axes[0].set_title("A. Held-out MAE_27 per (seed, slide) fold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    sub = spots[spots["Model"] == LEARNED_MODEL_NAMES["learned"]]
    if not sub.empty:
        sub = sub.sample(min(len(sub), 4000), random_state=0)
        col = np.where(
            sub["Region"] == "SUB_Plaque",
            np.where(sub["Genotype"] == "5xFAD", "#c0504d", "#f79646"),
            "#4f81bd",
        )
        axes[1].scatter(sub["beta_true"], sub["beta_hat"], s=6, alpha=0.5, c=col)
        lim = [0.0, max(sub["beta_true"].max(), sub["beta_hat"].max()) * 1.05]
        axes[1].plot(lim, lim, "k--", lw=0.8)
        rho = stats.spearmanr(sub["beta_true"], sub["beta_hat"])[0]
        axes[1].set_title(
            f"B. Learned vs. true diffusion rate (Spearman {rho:.2f})\n"
            "red = 5xFAD plaque niche, orange = WT SUB"
        )
    axes[1].set_xlabel("true beta (simulator, eval only)")
    axes[1].set_ylabel("learned beta (from H&E features)")

    if not calib.empty:
        agg = calib.groupby("Model", sort=False)[["Coverage_90_All", "Coverage_90_Present"]].mean()
        xx = np.arange(len(agg))
        axes[2].bar(xx - 0.18, agg["Coverage_90_All"], 0.36, label="all (spot, type)", color="#4f81bd")
        axes[2].bar(xx + 0.18, agg["Coverage_90_Present"], 0.36, label="present types (p>0.01)", color="#c0504d")
        axes[2].axhline(0.90, color="k", ls="--", lw=0.8, label="nominal 90%")
        axes[2].set_xticks(xx)
        axes[2].set_xticklabels([_short(m) for m in agg.index], rotation=20, ha="right", fontsize=8)
        axes[2].set_ylim(0, 1.05)
        axes[2].legend(frameon=False, fontsize=8)
    axes[2].set_title("C. Exact Laplace 90% interval coverage")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_spatial_slide_maps(
    slide: SpatialSlide,
    outputs: dict[str, tuple[np.ndarray, np.ndarray]],
    learned_res: dict | None,
    out_png: Path,
) -> None:
    """Renders 2x4 spatial maps on a held-out 5xFAD slide:
      Row 1: Disease-Associated Microglia (DAM) proportion — True, M0, M4, M6.
      Row 2: Per-spot MAE reduction (M0 - M6), True beta, Learned beta_hat, Mean 90% CI width.
    """
    assert slide.p_true is not None and slide.bleed_rate_true is not None
    x, y = slide.coords[:, 0], slide.coords[:, 1]
    dam_idx = [20, 21]
    dam_true = slide.p_true[:, dam_idx].sum(axis=1)
    dam_m0 = outputs["M0_Baseline"][1][:, dam_idx].sum(axis=1)
    dam_m4 = outputs["M4_Morpho_Bayesian"][1][:, dam_idx].sum(axis=1)
    m6_name = LEARNED_MODEL_NAMES["learned"]
    p_m6 = outputs[m6_name][1] if m6_name in outputs else outputs["M4_Morpho_Bayesian"][1]
    dam_m6 = p_m6[:, dam_idx].sum(axis=1)

    vmax_dam = max(float(np.percentile(dam_true, 99)), 0.15)
    mae_m0 = np.abs(outputs["M0_Baseline"][1] - slide.p_true).mean(axis=1)
    mae_m6 = np.abs(p_m6 - slide.p_true).mean(axis=1)
    mae_gain = mae_m0 - mae_m6
    gain_lim = max(float(np.percentile(np.abs(mae_gain), 98)), 0.005)

    beta_true = slide.bleed_rate_true
    beta_hat = learned_res["beta"] if learned_res is not None else np.zeros_like(beta_true)
    b_max = max(float(beta_true.max()), float(beta_hat.max()), 0.30)
    ci_width = (
        (learned_res["p_hi"] - learned_res["p_lo"]).mean(axis=1)
        if learned_res is not None
        else np.zeros_like(beta_true)
    )

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.6), dpi=200)
    specs = [
        (axes[0, 0], dam_true, "A. Ground-Truth DAM Proportion", "magma", 0.0, vmax_dam),
        (axes[0, 1], dam_m0, "B. M0 Baseline (DAM)", "magma", 0.0, vmax_dam),
        (axes[0, 2], dam_m4, "C. M4 Morpho-Bayes (DAM)", "magma", 0.0, vmax_dam),
        (axes[0, 3], dam_m6, "D. M6 Learned MorphoKernel (DAM)", "magma", 0.0, vmax_dam),
        (axes[1, 0], mae_gain, "E. Per-Spot MAE Gain (M0 - M6)", "RdBu_r", -gain_lim, gain_lim),
        (axes[1, 1], beta_true, "F. Ground-Truth Bleed Rate (beta)", "viridis", 0.0, b_max),
        (axes[1, 2], beta_hat, "G. Learned Bleed Rate (beta_hat)", "viridis", 0.0, b_max),
        (axes[1, 3], ci_width, "H. Mean 90% Laplace CI Width", "cividis", 0.0, float(np.percentile(ci_width, 99)) + 1e-4),
    ]

    b_mask = slide.is_boundary if slide.is_boundary is not None else np.zeros(x.shape[0], dtype=bool)
    for ax, vals, title, cmap, vmin, vmax in specs:
        sc = ax.scatter(x, y, c=vals, s=26, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="none")
        if np.any(b_mask):
            ax.scatter(
                x[b_mask], y[b_mask], facecolors="none", edgecolors="#ffffff",
                s=28, linewidths=0.35, alpha=0.45,
            )
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(
        f"Spatial Tissue Recovery & Uncertainty Diagnostics — Held-Out {slide.slide_id} (white rings = anatomical/plaque boundaries)",
        fontsize=11.5,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_stress_summary_figure(df_stress: pd.DataFrame, out_png: Path) -> None:
    """Plots out-of-distribution stress test MAE_27, MAE_Boundary, and MAE_DAM across regimes."""
    regimes = list(dict.fromkeys(df_stress["Regime"]))
    models = [m for m in ("M0_Baseline", "M4_Morpho_Bayesian", "M6a_Learned_NoUnmix", "M6b_Learned_GlobalKernel", "M6_Learned_MorphoKernel")
              if m in set(df_stress["Model"])]
    colors = {
        "M0_Baseline": "#7f7f7f",
        "M4_Morpho_Bayesian": "#2e75b6",
        "M6a_Learned_NoUnmix": "#f79646",
        "M6b_Learned_GlobalKernel": "#548235",
        "M6_Learned_MorphoKernel": "#c0504d",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=200)
    x = np.arange(len(regimes))
    width = 0.78 / max(len(models), 1)
    for ax, metric, title in zip(
        axes,
        ("MAE_27", "MAE_Boundary", "MAE_DAM"),
        ("A. OOD Stress: 27-Type MAE", "B. OOD Stress: Boundary MAE", "C. OOD Stress: 5xFAD DAM MAE"),
    ):
        for j, m in enumerate(models):
            sub = df_stress[df_stress["Model"] == m].groupby("Regime")[metric].mean()
            vals = [float(sub.get(r, np.nan)) for r in regimes]
            offset = (j - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width, label=_short(m), color=colors.get(m, "#1f4e78"))
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
