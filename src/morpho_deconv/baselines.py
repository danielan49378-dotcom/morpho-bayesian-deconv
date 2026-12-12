"""Faithful, strictly leak-free implementations of published spatial deconvolution baselines:
  - Ext_RCTD_PoissonLN (Cable et al., Nat. Biotechnol. 2022)
  - Ext_Tangram_KL (Biancalani et al., Nat. Methods 2021)
  - Ext_Cell2loc_NB (Kleshchevnikov et al., Nat. Biotechnol. 2022)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from morpho_deconv.types import SpatialSlide


def _observable_counts(slide: SpatialSlide) -> np.ndarray:
    return np.asarray(slide.counts, dtype=np.float64)


def solve_rctd_poisson_ln(
    slide: SpatialSlide,
    ref_g: np.ndarray,
    umi_scale: float = 1.0,
    sigma_platform: float = 0.60,
    sigma_ln: float = 0.45,
    n_iters: int = 160,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """RCTD-style two-step deconvolution: Empirical Bayes platform normalization + per-spot Poisson-LogNormal MAP.

    Zero lateral bleed modeling and zero histology priors (observable spot RNA counts only).
    """
    torch.manual_seed(seed)
    x_np = _observable_counts(slide)
    s_n, g_n = x_np.shape
    c_n = ref_g.shape[0]
    r_base = np.maximum(np.asarray(ref_g, dtype=np.float64), 1e-8)

    # Step 1: Fit bulk platform log-effect gamma_g under Empirical Bayes N(0, sigma_platform^2) shrinkage
    x_bulk = np.maximum(x_np.sum(axis=0), 1e-6)
    r_bulk = np.maximum(r_base.mean(axis=0), 1e-8)
    scale_bulk = float(x_bulk.sum() / max(float(r_bulk.sum()), 1e-8))
    raw_log_eff = np.log((x_bulk + 1.0) / (scale_bulk * r_bulk + 1.0))
    raw_log_eff -= float(raw_log_eff.mean())
    prec_ratio = 1.0 / (1.0 + 0.35 / max(sigma_platform ** 2, 1e-4))
    gamma_hat = np.clip(prec_ratio * raw_log_eff, -2.5, 2.5)
    r_adj = r_base * np.exp(gamma_hat)[None, :]
    r_eff = r_adj * max(float(umi_scale), 1e-6)

    # Quasi-Poisson-LogNormal dispersion alpha_pln = 1 / (exp(sigma_ln^2) - 1) ~ 1 / sigma_ln^2
    alpha_pln = 1.0 / max(math.exp(sigma_ln * sigma_ln) - 1.0, 1e-3)

    x_t = torch.as_tensor(x_np, dtype=torch.float32)
    r_t = torch.as_tensor(r_eff, dtype=torch.float32)
    a_t = torch.tensor(alpha_pln, dtype=torch.float32)

    # Ridge-initialized log-abundances
    pinv = np.linalg.solve(r_eff @ r_eff.T + 1.5 * np.eye(c_n), r_eff).T
    w0 = np.clip(x_np @ pinv, 1e-3, 150.0)
    u = torch.log(torch.as_tensor(w0, dtype=torch.float32)).requires_grad_(True)
    v = torch.zeros((s_n, 1), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([u, v], lr=6.0e-2)
    norm = float(s_n * g_n)
    for it in range(n_iters):
        lr_it = 6.0e-2 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr_it
        opt.zero_grad()
        w = torch.exp(u.clamp(-8.0, 6.0))
        y = torch.exp(v.clamp(-1.8, 1.8))
        mu = (y * (w @ r_t)).clamp_min(1e-8)
        log_a_mu = torch.log(a_t + mu)
        ll = (a_t * (torch.log(a_t) - log_a_mu) + x_t * (torch.log(mu) - log_a_mu)).sum()
        # Mild log-normal prior on spot scaling y_s
        lp = -0.5 * ((v / max(sigma_ln, 0.1)) ** 2).sum()
        loss = -(ll + lp) / norm
        loss.backward()
        opt.step()

    with torch.no_grad():
        w_out = torch.exp(u.clamp(-8.0, 6.0)).numpy().astype(np.float64)
    p_out = w_out / np.maximum(w_out.sum(axis=1, keepdims=True), 1e-12)
    return w_out, p_out


def solve_tangram_kl(
    slide: SpatialSlide,
    ref_g: np.ndarray,
    umi_scale: float = 1.0,
    entropy_w: float = 2e-3,
    n_iters: int = 220,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Tangram-style simplex mapping optimizing dual gene + spot cosine similarity plus entropy regularization."""
    torch.manual_seed(seed)
    x_np = _observable_counts(slide)
    s_n, g_n = x_np.shape
    c_n = ref_g.shape[0]
    r_np = np.maximum(np.asarray(ref_g, dtype=np.float64), 1e-8)

    x_t = torch.as_tensor(np.log1p(x_np), dtype=torch.float32)
    r_t = torch.as_tensor(np.log1p(r_np * max(float(umi_scale), 1e-6)), dtype=torch.float32)

    z = torch.zeros((s_n, c_n), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([z], lr=8.0e-2)
    for it in range(n_iters):
        lr_it = 8.0e-2 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr_it
        opt.zero_grad()
        p = torch.softmax(z, dim=1)
        x_hat = p @ r_t
        cos_g = F.cosine_similarity(x_hat, x_t, dim=0).mean()
        cos_s = F.cosine_similarity(x_hat, x_t, dim=1).mean()
        ent = -(p * torch.log(p.clamp_min(1e-8))).sum(dim=1).mean()
        loss = -cos_g - cos_s + entropy_w * (-ent)
        loss.backward()
        opt.step()

    with torch.no_grad():
        p_out = torch.softmax(z, dim=1).numpy().astype(np.float64)
    p_out /= np.maximum(p_out.sum(axis=1, keepdims=True), 1e-12)

    # Rescale total cell density from spot UMI divided by expected cell signature UMI
    mean_cell_umi = np.maximum((p_out @ r_np).sum(axis=1) * max(float(umi_scale), 1e-6), 1e-6)
    tot_w = np.clip(x_np.sum(axis=1) / mean_cell_umi, 0.25, 250.0)
    w_out = p_out * tot_w[:, None]
    return w_out, p_out


def solve_cell2loc_nb(
    slide: SpatialSlide,
    ref_g: np.ndarray,
    umi_scale: float = 1.0,
    prior_n_cells: float = 10.0,
    n_iters: int = 260,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Cell2location-style Negative Binomial Variational Bayes with per-gene scaling m_g, additive s_g,
    per-spot detection sensitivity y_s, and per-gene overdispersion alpha_g (zero H&E or diffusion)."""
    torch.manual_seed(seed)
    x_np = _observable_counts(slide)
    s_n, g_n = x_np.shape
    c_n = ref_g.shape[0]
    r_np = np.maximum(np.asarray(ref_g, dtype=np.float64) * max(float(umi_scale), 1e-6), 1e-8)

    x_t = torch.as_tensor(x_np, dtype=torch.float32)
    r_t = torch.as_tensor(r_np, dtype=torch.float32)

    pinv = np.linalg.solve(r_np @ r_np.T + 1.5 * np.eye(c_n), r_np).T
    w0 = np.clip(x_np @ pinv, 1e-3, 150.0)
    mu_u = torch.log(torch.as_tensor(w0, dtype=torch.float32)).requires_grad_(True)
    log_su = torch.full((s_n, c_n), math.log(0.12), dtype=torch.float32, requires_grad=True)
    v_s = torch.zeros((s_n, 1), dtype=torch.float32, requires_grad=True)
    log_m_g = torch.zeros((1, g_n), dtype=torch.float32, requires_grad=True)
    s_g_raw = torch.full((1, g_n), math.log(max(float(x_np.mean() * 0.05), 1e-3)), dtype=torch.float32, requires_grad=True)
    log_alpha = torch.full((1, g_n), math.log(5.0), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [mu_u, log_su, v_s], "lr": 5.5e-2},
        {"params": [log_m_g, s_g_raw, log_alpha], "lr": 1.5e-2},
    ])
    bases = [5.5e-2, 1.5e-2]
    norm = float(s_n * g_n)

    for it in range(n_iters):
        scale = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters, 1)))
        for pg, b in zip(opt.param_groups, bases):
            pg["lr"] = b * scale
        opt.zero_grad()

        s_vi = torch.exp(log_su.clamp(-6.0, 0.5))
        u_s = (mu_u + s_vi * torch.randn_like(mu_u)).clamp(-8.0, 6.0)
        w = torch.exp(u_s)
        y = torch.exp(v_s.clamp(-1.8, 1.8))
        m_g = torch.exp((log_m_g - log_m_g.mean()).clamp(-2.5, 2.5))
        s_g = F.softplus(s_g_raw)
        alpha = torch.exp(log_alpha).clamp(0.25, 180.0)

        mu = (y * ((w @ r_t) * m_g + s_g)).clamp_min(1e-8)
        log_a_mu = torch.log(alpha + mu)
        ll = (
            torch.lgamma(x_t + alpha) - torch.lgamma(alpha)
            + alpha * (torch.log(alpha) - log_a_mu)
            + x_t * (torch.log(mu) - log_a_mu)
        ).sum()

        # Hierarchical Gamma/Normal-like priors on total abundance & gene technology effects + variational entropy
        t_tot = w.sum(dim=1)
        lp = (
            -0.5 * ((torch.log(t_tot / max(prior_n_cells, 0.5)) / 0.85) ** 2).sum()
            - 0.5 * ((v_s / 0.55) ** 2).sum()
            - 0.5 * ((log_m_g / 0.60) ** 2).sum()
            + log_su.sum()
        )
        loss = -(ll + lp) / norm
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_vi = torch.exp(log_su.clamp(-6.0, 0.5))
        u_samp = (mu_u[None] + s_vi[None] * torch.randn((80, s_n, c_n))).clamp(-8.0, 6.0)
        w_samp = torch.exp(u_samp)
        p_out = (w_samp / w_samp.sum(dim=2, keepdim=True)).mean(dim=0).numpy().astype(np.float64)
        p_out /= np.maximum(p_out.sum(axis=1, keepdims=True), 1e-12)
        w_out = (w_samp.mean(dim=0)).numpy().astype(np.float64)
    return w_out, p_out


def evaluate_external_baselines(
    slide: SpatialSlide,
    ref_g: np.ndarray,
    umi_scale: float = 1.0,
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Runs strictly leak-free published deconvolution baselines: RCTD, Tangram, and Cell2location."""
    return {
        "Ext_Tangram_KL": solve_tangram_kl(slide, ref_g, umi_scale=umi_scale, seed=seed),
        "Ext_RCTD_PoissonLN": solve_rctd_poisson_ln(slide, ref_g, umi_scale=umi_scale, seed=seed),
        "Ext_Cell2loc_NB": solve_cell2loc_nb(slide, ref_g, umi_scale=umi_scale, seed=seed),
    }
