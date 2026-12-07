"""Evaluation metrics, calibration diagnostics, and paired statistical tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from morpho_deconv.types import CELL_TYPES, LINEAGE_MAP, SpatialSlide


def _safe_pearsonr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2 or float(np.std(a)) <= 1e-8 or float(np.std(b)) <= 1e-8:
        return 0.0
    return float(stats.pearsonr(a, b)[0])


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    m = 0.5 * (p + q)
    return np.maximum(0.5 * (np.sum(p * np.log(p / m), axis=1) + np.sum(q * np.log(q / m), axis=1)), 0.0)


def column_correlations(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    keep = (a.std(axis=0) > 1e-6) & (b.std(axis=0) > 1e-6)
    if not np.any(keep):
        return 0.0, 0.0
    av, bv = a[:, keep], b[:, keep]
    an = (av - av.mean(axis=0)) / av.std(axis=0)
    bn = (bv - bv.mean(axis=0)) / bv.std(axis=0)
    r = float(np.mean(an * bn))

    ar = np.argsort(np.argsort(av, axis=0), axis=0).astype(np.float64)
    br = np.argsort(np.argsort(bv, axis=0), axis=0).astype(np.float64)
    arn = (ar - ar.mean(axis=0)) / (ar.std(axis=0) + 1e-12)
    brn = (br - br.mean(axis=0)) / (br.std(axis=0) + 1e-12)
    return r, float(np.mean(arn * brn))


def collapse_lineages(p: np.ndarray, cell_types: list[str] | None = None) -> np.ndarray:
    cts = cell_types or CELL_TYPES
    names = sorted({LINEAGE_MAP[ct] for ct in cts})
    idx = {name: i for i, name in enumerate(names)}
    out = np.zeros((p.shape[0], len(names)), dtype=np.float64)
    for c, ct in enumerate(cts):
        out[:, idx[LINEAGE_MAP[ct]]] += p[:, c]
    return out


def block_bootstrap(
    coords: np.ndarray, diffs: np.ndarray, block_um: float = 500.0, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float, float]:
    bids = (
        np.floor(coords[:, 0] / block_um).astype(np.int64) * 100000
        + np.floor(coords[:, 1] / block_um).astype(np.int64)
    )
    _, inv, counts = np.unique(bids, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=diffs, minlength=len(counts))

    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, len(counts), size=(n_boot, len(counts)))
    means = sums[b_idx].sum(axis=1) / np.maximum(counts[b_idx].sum(axis=1), 1)

    low, high = np.percentile(means, [2.5, 97.5])
    p_val = min(1.0, 2.0 * min(float(np.mean(means >= 0.0)), float(np.mean(means <= 0.0))))
    return float(np.mean(diffs)), float(low), float(high), p_val


def fdr_bh(p_vals: np.ndarray) -> np.ndarray:
    p = np.asarray(p_vals, dtype=np.float64)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def evaluate_slide(
    slide: SpatialSlide,
    outputs: dict[str, tuple[np.ndarray, np.ndarray]],
    kept_indices: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluates predicted (w, p) against simulator truth. Supports partial references (`kept_indices`)."""
    p_true = slide.p_true
    w_tot_true = slide.w_true.sum(axis=1)
    assert p_true is not None and slide.w_true is not None
    if kept_indices is not None:
        p_true_eval = p_true[:, kept_indices]
        p_true_eval = p_true_eval / np.maximum(p_true_eval.sum(axis=1, keepdims=True), 1e-12)
        eval_cts = [CELL_TYPES[i] for i in kept_indices]
    else:
        p_true_eval = p_true
        eval_cts = CELL_TYPES
    p9_true = collapse_lineages(p_true_eval, eval_cts)
    dam_idx = [i for i, ct in enumerate(eval_cts) if "DAM" in ct]
    react_idx = [i for i, ct in enumerate(eval_cts) if ct in ("Astro_Reactive_Gfap", "Microglia_DAM_Stage1", "Microglia_DAM_Stage2")]

    rows, spot_mae = [], {}
    for name, (w_pred, p_pred) in outputs.items():
        err = np.abs(p_pred - p_true_eval)
        mae_s = err.mean(axis=1)
        spot_mae[name] = mae_s
        p9_pred = collapse_lineages(p_pred, eval_cts)
        r_val, rho_val = column_correlations(p_pred, p_true_eval)
        w_tot_pred = w_pred.sum(axis=1)
        r_tot = _safe_pearsonr(w_tot_pred, w_tot_true)

        if len(react_idx) == 3 and kept_indices is None:
            glia_pred = w_pred[:, 18] + w_pred[:, 20] + 1.8 * w_pred[:, 21]
        else:
            glia_pred = w_pred[:, react_idx].sum(axis=1) if react_idx else w_tot_pred
        r_pig = _safe_pearsonr(glia_pred, slide.pig_score) if slide.pig_score is not None else float("nan")

        b_mask = slide.is_boundary
        rows.append({
            "Slide": slide.slide_id,
            "Genotype": slide.genotype,
            "Model": name,
            "MAE_27": float(mae_s.mean()),
            "JSD_27": float(js_divergence(p_pred, p_true_eval).mean()),
            "MAE_9": float(np.abs(p9_pred - p9_true).mean()),
            "Pearson_r": r_val,
            "Spearman_rho": rho_val,
            "MAE_Cells": float(np.mean(np.abs(w_tot_pred - w_tot_true))),
            "r_Cells": float(r_tot),
            "MAE_Boundary": float(mae_s[b_mask].mean()) if (b_mask is not None and np.any(b_mask)) else float("nan"),
            "MAE_Interior": float(mae_s[~b_mask].mean()) if (b_mask is not None and np.any(~b_mask)) else float("nan"),
            "MAE_DAM": float(err[:, dam_idx].mean()) if dam_idx else float("nan"),
            "r_PIG": float(r_pig),
        })
    return pd.DataFrame(rows), spot_mae


def learned_diagnostics(
    slide: SpatialSlide, name: str, res: dict, seed: int, kept_indices: list[int] | None = None
) -> tuple[dict, dict, pd.DataFrame]:
    p_true = slide.p_true
    assert p_true is not None and slide.bleed_rate_true is not None
    if kept_indices is not None:
        p_true = p_true[:, kept_indices]
        p_true = p_true / np.maximum(p_true.sum(axis=1, keepdims=True), 1e-12)
    inside = (res["p_lo"] <= p_true) & (p_true <= res["p_hi"])
    present = p_true > 0.01
    calib = {
        "Seed": seed,
        "Slide": slide.slide_id,
        "Model": name,
        "Coverage_90_All": float(inside.mean()),
        "Coverage_90_Present": float(inside[present].mean()) if np.any(present) else float("nan"),
        "Mean_CI_Width": float((res["p_hi"] - res["p_lo"]).mean()),
        **{f"hyper_{k}": v for k, v in res["hyper"].items()},
    }

    beta_hat, beta_true = res["beta"], slide.bleed_rate_true
    sub = slide.regions == "SUB_Plaque"
    x_design = np.column_stack([np.ones_like(beta_hat), slide.n_tilde, sub.astype(float)])
    coef_hat = np.linalg.lstsq(x_design, beta_hat, rcond=None)[0]
    coef_true = np.linalg.lstsq(x_design, beta_true, rcond=None)[0]
    rho = stats.spearmanr(beta_hat, beta_true)[0] if beta_hat.std() > 1e-6 else float("nan")
    beta_row = {
        "Seed": seed,
        "Slide": slide.slide_id,
        "Genotype": slide.genotype,
        "Model": name,
        "Spearman_beta": float(rho),
        "Beta_hat_mean": float(beta_hat.mean()),
        "Beta_true_mean": float(beta_true.mean()),
        "Beta_hat_SUB": float(beta_hat[sub].mean()) if np.any(sub) else float("nan"),
        "Beta_true_SUB": float(beta_true[sub].mean()) if np.any(sub) else float("nan"),
        "Beta_hat_other": float(beta_hat[~sub].mean()) if np.any(~sub) else float("nan"),
        "Beta_true_other": float(beta_true[~sub].mean()) if np.any(~sub) else float("nan"),
        "SUB_effect_hat_adj_density": float(coef_hat[2]),
        "SUB_effect_true_adj_density": float(coef_true[2]),
    }
    spots = pd.DataFrame({
        "Seed": seed,
        "Slide": slide.slide_id,
        "Genotype": slide.genotype,
        "Model": name,
        "Region": slide.regions.astype(str),
        "n_tilde": slide.n_tilde,
        "beta_hat": beta_hat,
        "beta_true": beta_true,
    })
    return calib, beta_row, spots


def slide_level_tests(
    df: pd.DataFrame,
    contrasts: list[tuple[str, str]],
    metrics: tuple[str, ...] = ("MAE_27", "MAE_Boundary", "MAE_DAM"),
    n_boot: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Paired tests with the (seed, slide) fold as the unit of replication."""
    rng = np.random.default_rng(seed)
    rows = []
    for metric in metrics:
        piv = df.pivot_table(index=["Seed", "Slide"], columns="Model", values=metric)
        for a, b in contrasts:
            if a not in piv.columns or b not in piv.columns:
                continue
            d = (piv[a] - piv[b]).to_numpy()
            n = d.size
            boot = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p_w = float(stats.wilcoxon(d).pvalue) if n >= 5 and np.any(d != 0) else float("nan")
            rows.append({
                "Metric": metric,
                "Model": a,
                "Reference": b,
                "n_units": n,
                "Mean_Delta": float(d.mean()),
                "Pct_Change": 100.0 * float(d.mean()) / float(piv[b].mean()),
                "CI_95_Low": float(lo),
                "CI_95_High": float(hi),
                "Wins": int((d < 0).sum()),
                "Wilcoxon_p": p_w,
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        ok = out["Wilcoxon_p"].notna()
        out["q_FDR"] = np.nan
        out.loc[ok, "q_FDR"] = fdr_bh(out.loc[ok, "Wilcoxon_p"].values)
    return out
