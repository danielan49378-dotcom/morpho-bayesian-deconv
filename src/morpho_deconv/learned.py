"""PyTorch Variational Empirical Bayes deconvolution with histology-conditioned lateral diffusion."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import numpy as np
from scipy import spatial
import torch
from torch import nn
import torch.nn.functional as F

from morpho_deconv.graphs import estimate_spot_pitch

BETA_MAX = 0.42
SIGMA_Y_FLOOR, SIGMA_Y_MAX = 0.45, 0.85
GENE_EFF_PRIOR_SD = 0.50
SIGMA_N_FLOOR, SIGMA_N_MAX = 0.06, 0.12
SIGMA_CLR_FLOOR = 0.45
SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX = 0.25, 2.50


def select_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class SlideTensors:
    n_tissue: int
    n_all: int
    pitch: float
    counts_t: torch.Tensor
    counts_all: torch.Tensor
    tt_row: torch.Tensor
    tt_col: torch.Tensor
    tt_dist: torch.Tensor
    tt_feat: torch.Tensor
    has_tt_nb: torch.Tensor
    all_src: torch.Tensor
    all_dst: torch.Tensor
    all_dist: torch.Tensor
    adj_gated: torch.Tensor
    adj_bleed_sum: np.ndarray
    node_raw: np.ndarray
    prior_raw: np.ndarray
    node_feat: torch.Tensor | None
    prior_feat: torch.Tensor | None
    log_n: torch.Tensor
    strata: torch.Tensor
    log_bg_init: torch.Tensor
    init_logw: torch.Tensor

    def to(self, device: torch.device) -> "SlideTensors":
        for name in (
            "counts_t", "counts_all", "tt_row", "tt_col", "tt_dist", "tt_feat", "has_tt_nb",
            "all_src", "all_dst", "all_dist", "adj_gated",
            "node_feat", "prior_feat", "log_n", "strata", "log_bg_init", "init_logw",
        ):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                setattr(self, name, val.to(device))
        return self


def _local_neighbor_features(slide, he_z: np.ndarray, n_med: float, pitch: float) -> np.ndarray:
    n = slide.coords.shape[0]
    _, nn_idx = spatial.cKDTree(slide.coords).query(slide.coords, k=min(7, n), distance_upper_bound=1.5 * pitch)
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)
    out = np.zeros((n, 6), dtype=np.float64)
    for s in range(n):
        nbs = [j for j in nn_idx[s, 1:] if j < n]
        if nbs:
            d_cos = 1.0 - (morph[nbs] @ morph[s])
            out[s, 0] = float(np.mean(d_cos))
            out[s, 1] = float(np.max(d_cos))
            out[s, 2] = float(np.mean(np.abs(slide.strata[nbs] - slide.strata[s]).sum(axis=1)))
            out[s, 3] = float(np.mean(np.abs(slide.n_tilde[nbs] - slide.n_tilde[s])) / n_med)
            out[s, 4] = float(np.mean(np.linalg.norm(he_z[nbs] - he_z[s], axis=1)))
    out[:, 5] = slide.adj_bleed.sum(axis=1)
    return out


def build_slide_tensors(slide, init_w: np.ndarray, dtype=torch.float32) -> SlideTensors:
    """Packages strictly observable slide quantities into PyTorch tensors (sparse COO adj_gated)."""
    s_n, g_n = slide.counts.shape
    pitch = estimate_spot_pitch(slide.coords)
    rad, dist_scale = 2.1 * pitch, 100.0 / pitch

    off_c = slide.off_coords if slide.off_coords is not None else np.zeros((0, 2))
    off_x = slide.off_counts if slide.off_counts is not None else np.zeros((0, g_n))
    coords = np.vstack([slide.coords, off_c])
    counts_all = np.vstack([slide.counts, off_x]).astype(np.float64)

    n_med = max(float(np.median(slide.n_tilde)), 1e-3)
    he_feats = slide.he_feats if slide.he_feats is not None else np.zeros((s_n, 8))
    he_z = (he_feats - he_feats.mean(0, keepdims=True)) / (he_feats.std(0, keepdims=True) + 1e-6)
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)

    t_pairs = spatial.cKDTree(slide.coords).query_pairs(r=rad, output_type="ndarray")
    if t_pairs.size:
        tt_row = np.concatenate([t_pairs[:, 0], t_pairs[:, 1]])
        tt_col = np.concatenate([t_pairs[:, 1], t_pairs[:, 0]])
        tt_dist = np.linalg.norm(slide.coords[tt_row] - slide.coords[tt_col], axis=1) * dist_scale
        tt_feat = np.stack([
            tt_dist / 100.0,
            1.0 - np.sum(morph[tt_row] * morph[tt_col], axis=1),
            np.abs(slide.n_tilde[tt_row] - slide.n_tilde[tt_col]) / n_med,
            np.abs(slide.strata[tt_row] - slide.strata[tt_col]).sum(axis=1),
            np.linalg.norm(he_z[tt_row] - he_z[tt_col], axis=1),
        ], axis=1)
        has_tt_nb = (np.bincount(tt_row, minlength=s_n) > 0).astype(np.float64)
    else:
        tt_row = tt_col = np.zeros(0, dtype=np.int64)
        tt_dist, tt_feat = np.zeros(0), np.zeros((0, 5))
        has_tt_nb = np.zeros(s_n, dtype=np.float64)

    pairs = spatial.cKDTree(coords).query_pairs(r=rad, output_type="ndarray")
    if pairs.size:
        all_src = np.concatenate([pairs[:, 0], pairs[:, 1]])
        all_dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
        keep = all_src < s_n
        all_src, all_dst = all_src[keep], all_dst[keep]
        all_dist = np.linalg.norm(coords[all_src] - coords[all_dst], axis=1) * dist_scale
    else:
        all_src = all_dst = np.zeros(0, dtype=np.int64)
        all_dist = np.zeros(0)

    nb_feats = _local_neighbor_features(slide, he_z, n_med, pitch)
    n_pca_node = min(6, slide.plip_pca.shape[1])
    node_raw = np.hstack([nb_feats, (slide.n_tilde / n_med)[:, None], slide.strata, he_z, slide.plip_pca[:, :n_pca_node]])
    prior_raw = np.hstack([slide.plip_pca, slide.adj_gated @ slide.plip_pca, he_z, slide.strata, np.log(np.maximum(slide.n_tilde, 0.5))[:, None]])

    ag_r, ag_c = np.nonzero(slide.adj_gated > 1e-12)
    adj_sp = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack([ag_r, ag_c]), dtype=torch.long),
        torch.as_tensor(slide.adj_gated[ag_r, ag_c], dtype=dtype),
        size=(s_n, s_n), dtype=dtype, check_invariants=False,
    ).coalesce()

    mean_prof = slide.counts.mean(axis=0)
    mean_prof = mean_prof / max(float(mean_prof.sum()), 1e-8)
    bg0 = 0.12 * np.median(slide.counts.sum(axis=1)) / g_n * (0.5 + 0.5 * g_n * mean_prof)

    t = lambda a: torch.as_tensor(a, dtype=dtype)
    return SlideTensors(
        n_tissue=s_n, n_all=coords.shape[0], pitch=pitch,
        counts_t=t(slide.counts.astype(np.float64)), counts_all=t(counts_all),
        tt_row=torch.as_tensor(tt_row, dtype=torch.long), tt_col=torch.as_tensor(tt_col, dtype=torch.long),
        tt_dist=t(tt_dist), tt_feat=t(tt_feat), has_tt_nb=t(has_tt_nb),
        all_src=torch.as_tensor(all_src, dtype=torch.long), all_dst=torch.as_tensor(all_dst, dtype=torch.long),
        all_dist=t(all_dist), adj_gated=adj_sp, adj_bleed_sum=slide.adj_bleed.sum(axis=1),
        node_raw=node_raw, prior_raw=prior_raw, node_feat=None, prior_feat=None,
        log_n=t(np.log(np.maximum(slide.n_tilde, 0.5))),
        strata=t(np.clip(slide.strata, 1e-4, 1.0)),
        log_bg_init=t(np.log(np.maximum(bg0, 1e-6))),
        init_logw=t(np.log(np.clip(init_w, 1e-3, 200.0))),
    )


def segment_softmax(logits: torch.Tensor, seg: torch.Tensor, n_seg: int) -> torch.Tensor:
    if logits.numel() == 0:
        return logits
    seg_max = torch.full((n_seg,), -1e9, dtype=logits.dtype, device=logits.device).scatter_reduce(
        0, seg, logits, reduce="amax", include_self=True
    )
    ex = torch.exp((logits - seg_max[seg]).clamp(-40.0, 0.0))
    denom = torch.zeros(n_seg, dtype=logits.dtype, device=logits.device).index_add(0, seg, ex)
    return ex / denom[seg].clamp_min(1e-12)


def nb_log_prob(x: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    log_a_mu = torch.log(alpha + mu)
    return (
        torch.lgamma(x + alpha) - torch.lgamma(alpha) - torch.lgamma(x + 1.0)
        + alpha * (torch.log(alpha) - log_a_mu) + x * (torch.log(mu) - log_a_mu)
    )


class LearnedBleedModel(nn.Module):
    """Unified Variational Empirical Bayes model with histology-conditioned lateral diffusion."""

    def __init__(
        self, ref: np.ndarray, stratum_mask: np.ndarray, d_edge: int, d_node: int, d_prior: int,
        mode: str = "learned", dtype=torch.float32,
    ):
        super().__init__()
        if mode not in ("none", "global", "learned"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.register_buffer("ref", torch.as_tensor(ref, dtype=dtype))
        self.register_buffer("smask", torch.as_tensor(stratum_mask, dtype=dtype))
        n_types, n_genes = ref.shape

        self.prior_mlp = nn.Sequential(nn.Linear(d_prior, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, n_types))
        self.beta_mlp = nn.Sequential(nn.Linear(d_node, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1))
        self.edge_mlp = nn.Sequential(nn.Linear(d_edge, 16), nn.SiLU(), nn.Linear(16, 1))
        with torch.no_grad():
            for layer in (self.beta_mlp[-1], self.edge_mlp[-1]):
                layer.weight.zero_()
                layer.bias.zero_()

        self.log_lambda = nn.Parameter(torch.tensor(math.log(70.0), dtype=dtype))
        self.beta_logit = nn.Parameter(torch.tensor(-1.1, dtype=dtype))
        self.raw_beta_mod = nn.Parameter(torch.tensor(0.55, dtype=dtype))
        self.log_alpha_nb = nn.Parameter(torch.full((n_genes,), math.log(5.0), dtype=dtype))
        self.gene_eff_raw = nn.Parameter(torch.zeros(n_genes, dtype=dtype))
        self.log_sigma_n = nn.Parameter(torch.tensor(math.log(0.12), dtype=dtype))
        self.log_sigma_y = nn.Parameter(torch.tensor(math.log(0.55), dtype=dtype))
        self.log_sigma_clr = nn.Parameter(torch.full((n_types,), math.log(1.5), dtype=dtype))
        self.log_sigma_graph = nn.Parameter(torch.full((n_types,), math.log(0.60), dtype=dtype))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(10.0), dtype=dtype))
        self.confusion_logits = nn.Parameter(3.0 * torch.eye(3, dtype=dtype))
        self.to(dtype)

    def gene_eff(self) -> torch.Tensor:
        return self.gene_eff_raw - self.gene_eff_raw.mean()

    def confusion(self) -> torch.Tensor:
        return torch.softmax(self.confusion_logits, dim=1)

    def spot_beta(self, st: SlideTensors) -> torch.Tensor:
        if self.mode == "none":
            return torch.zeros(st.n_tissue, dtype=st.counts_t.dtype, device=st.counts_t.device)
        if self.mode == "global":
            return (BETA_MAX * torch.sigmoid(self.beta_logit)).expand(st.n_tissue)
        mod = F.softplus(self.raw_beta_mod).clamp(0.15, 2.0)
        return BETA_MAX * torch.sigmoid(self.beta_logit + mod * torch.tanh(self.beta_mlp(st.node_feat).squeeze(-1)))

    def edge_kernel(self, st: SlideTensors) -> torch.Tensor:
        lam = torch.exp(self.log_lambda).clamp(30.0, 180.0)
        logits = -st.tt_dist / lam
        if self.mode == "learned":
            logits = logits + 2.5 * torch.tanh(self.edge_mlp(st.tt_feat).squeeze(-1))
        return segment_softmax(logits, st.tt_row, st.n_tissue)

    def capture_tissue(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        if self.mode == "none" or st.tt_row.numel() == 0:
            return w
        beta = self.spot_beta(st) * st.has_tt_nb
        k_tt = self.edge_kernel(st)
        inflow = torch.zeros_like(w).index_add(0, st.tt_row, k_tt[:, None] * w[st.tt_col])
        return (1.0 - beta)[:, None] * w + beta[:, None] * inflow

    def capture_all(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        out = torch.zeros(st.n_all, w.shape[1], dtype=w.dtype, device=w.device)
        out[: st.n_tissue] = self.capture_tissue(w, st)
        if st.n_all == st.n_tissue or self.mode == "none" or st.all_src.numel() == 0:
            return out
        lam = torch.exp(self.log_lambda).clamp(30.0, 180.0)
        beta = self.spot_beta(st)
        k_all = segment_softmax(-st.all_dist / lam, st.all_src, st.n_tissue)
        off_m = st.all_dst >= st.n_tissue
        if torch.any(off_m):
            out.index_add_(0, st.all_dst[off_m], (k_all[off_m] * beta[st.all_src[off_m]])[:, None] * w[st.all_src[off_m]])
        return out

    def neg_elbo(self, st: SlideTensors, local: dict, n_mc: int = 1, training: bool = False) -> torch.Tensor:
        m, log_s, v_t, log_bg = local["m"], local["log_s"], local["v"], local["log_bg"]
        ref_eff = self.ref * torch.exp(self.gene_eff())[None, :]
        alpha = torch.exp(self.log_alpha_nb).clamp(0.2, 200.0)
        bg, y_t = torch.exp(log_bg), torch.exp(v_t.clamp(-2.0, 2.0))

        mu_clr = self.prior_mlp(st.prior_feat)
        sd_clr = torch.exp(self.log_sigma_clr).clamp_min(SIGMA_CLR_FLOOR)
        sd_graph = torch.exp(self.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX)
        sd_n = torch.exp(self.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX)
        kappa = torch.exp(self.log_kappa).clamp(1.0, 80.0)
        log_f, conf = torch.log(st.strata), self.confusion()

        exp_ll = 0.0
        for _ in range(n_mc):
            u = (m + torch.exp(log_s) * torch.randn_like(m)).clamp(-8.0, 6.0)
            w = torch.exp(u)
            t = w.sum(dim=1)
            p = w / t[:, None]
            clr = u - u.mean(dim=1, keepdim=True)

            mu = y_t[:, None] * (self.capture_tissue(w, st) @ ref_eff + bg[None, :])
            ll = nb_log_prob(st.counts_t, mu.clamp_min(1e-8), alpha[None, :]).sum()
            ll = ll + torch.distributions.Normal(st.log_n, sd_n).log_prob(torch.log(t)).sum()
            ll = ll + torch.distributions.Normal(mu_clr, sd_clr[None, :]).log_prob(clr.detach() if training else clr).sum()

            kq = kappa * (p @ self.smask.T @ conf).clamp_min(1e-4)
            ll = ll + (torch.lgamma(kappa) - torch.lgamma(kq).sum(1) + ((kq - 1.0) * log_f).sum(1)).sum()

            diff_clr = clr - torch.sparse.mm(st.adj_gated, clr)
            ll = ll + torch.distributions.Normal(0.0, sd_graph[None, :]).log_prob(diff_clr.detach() if training else diff_clr).sum()
            exp_ll = exp_ll + ll / n_mc

        sd_y = torch.exp(self.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX)
        lp = torch.distributions.Normal(0.0, sd_y).log_prob(v_t.detach() if training else v_t).sum()
        lp = lp - 0.5 * ((self.gene_eff() / GENE_EFF_PRIOR_SD) ** 2).sum()
        return -(exp_ll + lp + log_s.sum())

    @torch.no_grad()
    def laplace_covariance(self, st: SlideTensors, local: dict) -> torch.Tensor:
        """Exact float64 (C+1)x(C+1) Müller (2013) HC1 Bayesian sandwich covariance over (u_s, v_s)."""
        m = local["m"].clamp(-8.0, 6.0)
        w = torch.exp(m)
        p = w / w.sum(dim=1, keepdim=True)
        s_n, c_n = w.shape
        device, dtype = w.device, w.dtype

        ref_eff = self.ref * torch.exp(self.gene_eff())[None, :]
        alpha = torch.exp(self.log_alpha_nb).clamp(0.2, 200.0)
        bg, y_t = torch.exp(local["log_bg"]), torch.exp(local["v"].clamp(-2.0, 2.0))
        sd_y = torch.exp(self.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX)

        mu = (y_t[:, None] * (self.capture_tissue(w, st) @ ref_eff + bg[None, :])).clamp_min(1e-8)
        info_mu = alpha[None, :] / (mu * (alpha[None, :] + mu))
        hc1 = float(st.counts_t.shape[1]) / float(max(st.counts_t.shape[1] - (c_n + 1), 1))
        score_mu = (st.counts_t / mu) - ((st.counts_t + alpha[None, :]) / (mu + alpha[None, :]))
        meat_mu = torch.maximum(hc1 * (score_mu * score_mu), info_mu)

        if self.mode == "none" or st.tt_row.numel() == 0:
            diag_m = torch.ones(s_n, dtype=dtype, device=device)
            a_bread, a_meat = (y_t[:, None] ** 2) * info_mu, (y_t[:, None] ** 2) * meat_mu
        else:
            beta, k_tt = self.spot_beta(st) * st.has_tt_nb, self.edge_kernel(st)
            diag_m = 1.0 - beta
            diag_w = (y_t * diag_m) ** 2
            edge_w = (y_t[st.tt_row] * beta[st.tt_row] * k_tt) ** 2
            a_bread = (diag_w[:, None] * info_mu).index_add(0, st.tt_col, edge_w[:, None] * info_mu[st.tt_row])
            a_meat = (diag_w[:, None] * meat_mu).index_add(0, st.tt_col, edge_w[:, None] * meat_mu[st.tt_row])

        h_nb = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        j_nb = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        ref_t = ref_eff.T
        for s0 in range(0, s_n, 128):
            s1 = min(s0 + 128, s_n)
            wb = w[s0:s1]
            ww = wb[:, :, None] * wb[:, None, :]
            h_nb[s0:s1, :c_n, :c_n] = torch.matmul(ref_eff[None] * a_bread[s0:s1, None, :], ref_t) * ww
            j_nb[s0:s1, :c_n, :c_n] = torch.matmul(ref_eff[None] * a_meat[s0:s1, None, :], ref_t) * ww
            scale_uv = (y_t[s0:s1] * diag_m[s0:s1])[:, None] * mu[s0:s1]
            h_uv = torch.matmul(scale_uv * info_mu[s0:s1], ref_t) * wb
            j_uv = torch.matmul(scale_uv * meat_mu[s0:s1], ref_t) * wb
            h_nb[s0:s1, :c_n, c_n] = h_nb[s0:s1, c_n, :c_n] = h_uv
            j_nb[s0:s1, :c_n, c_n] = j_nb[s0:s1, c_n, :c_n] = j_uv
        h_nb[:, c_n, c_n] = (mu * mu * info_mu).sum(dim=1)
        j_nb[:, c_n, c_n] = (mu * mu * meat_mu).sum(dim=1)

        h_prior = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        h_prior[:, c_n, c_n] = 1.0 / (sd_y ** 2)
        sd_n = torch.exp(self.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX)
        h_prior[:, :c_n, :c_n] += (1.0 / (sd_n ** 2)) * (p[:, :, None] * p[:, None, :])

        p_clr = torch.eye(c_n, dtype=dtype, device=device) - (1.0 / c_n)
        sd_clr = torch.exp(self.log_sigma_clr).clamp_min(SIGMA_CLR_FLOOR)
        h_prior[:, :c_n, :c_n] += (p_clr.T @ (torch.diag(1.0 / (sd_clr ** 2)) @ p_clr))[None]

        kappa = torch.exp(self.log_kappa).clamp(1.0, 80.0)
        m_sc = self.confusion().T @ self.smask
        q = (p @ m_sc.T).clamp_min(1e-4)
        j_q = p[:, None, :] * (m_sc[None] - q[:, :, None])
        jq_diag = torch.einsum("skc,sk,skd->scd", j_q, torch.special.polygamma(1, kappa * q), j_q)
        jq_sum = j_q.sum(dim=1)
        h_prior[:, :c_n, :c_n] += (kappa ** 2) * (jq_diag - torch.special.polygamma(1, kappa) * (jq_sum[:, :, None] * jq_sum[:, None, :]))

        eye_j = torch.eye(c_n + 1, dtype=torch.float64, device=device)
        bread = (h_nb + h_prior).to(torch.float64)
        meat = (j_nb + h_prior).to(torch.float64)
        bread = 0.5 * (bread + bread.transpose(1, 2)) + 1e-3 * eye_j[None]
        meat = 0.5 * (meat + meat.transpose(1, 2)) + 1e-3 * eye_j[None]
        bread_inv = torch.linalg.inv(bread)
        cov = torch.matmul(torch.matmul(bread_inv, meat), bread_inv)[:, :c_n, :c_n]
        return (0.5 * (cov + cov.transpose(1, 2))).to(dtype)


def _init_local(st: SlideTensors) -> dict:
    return {
        "m": st.init_logw.clone().requires_grad_(True),
        "log_s": torch.full_like(st.init_logw, math.log(0.10)).requires_grad_(True),
        "v": torch.zeros(st.n_tissue, dtype=st.init_logw.dtype, device=st.init_logw.device, requires_grad=True),
        "log_bg": st.log_bg_init.clone().requires_grad_(True),
    }


def _step_lr(opt: torch.optim.Optimizer, bases: list[float], it: int, n_iters: int) -> None:
    scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters, 1)))
    for g, b in zip(opt.param_groups, bases):
        g["lr"] = b * scale


class LearnedDeconvolver:
    """Two-stage Variational Empirical Bayes trainer and sandwich-HPD inferencer."""

    def __init__(
        self, ref_scaled: np.ndarray, stratum_mask: np.ndarray, mode: str = "learned",
        train_iters: int = 800, test_iters: int = 550, seed: int = 0, device: str = "auto",
    ):
        self.ref, self.smask, self.mode = ref_scaled, stratum_mask, mode
        self.train_iters, self.test_iters, self.seed = train_iters, test_iters, seed
        self.device = select_device(device)
        self.model: LearnedBleedModel | None = None
        self.node_stats: tuple[np.ndarray, np.ndarray] | None = None
        self.prior_stats: tuple[np.ndarray, np.ndarray] | None = None
        self._final_loss: float = float("nan")
        self._stage1_locals: list[dict] | None = None

    def _standardize(self, st: SlideTensors) -> None:
        assert self.node_stats is not None and self.prior_stats is not None
        (nm, ns), (pm, ps) = self.node_stats, self.prior_stats
        st.node_feat = torch.as_tensor((st.node_raw - nm) / ns, dtype=st.counts_t.dtype, device=self.device)
        st.prior_feat = torch.as_tensor((st.prior_raw - pm) / ps, dtype=st.counts_t.dtype, device=self.device)

    def fit_stage1(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        torch.manual_seed(self.seed)
        node_all = np.vstack([s.node_raw for s in train])
        prior_all = np.vstack([s.prior_raw for s in train])
        self.node_stats = (node_all.mean(0), node_all.std(0) + 1e-6)
        self.prior_stats = (prior_all.mean(0), prior_all.std(0) + 1e-6)
        for st in train:
            st.to(self.device)
            self._standardize(st)

        self.model = LearnedBleedModel(
            self.ref, self.smask, train[0].tt_feat.shape[1], node_all.shape[1], prior_all.shape[1],
            mode="none", dtype=train[0].counts_t.dtype,
        ).to(self.device)
        locals_ = [_init_local(st) for st in train]
        prior_params = list(self.model.prior_mlp.parameters())
        skip_ids = {
            id(p) for p in prior_params + list(self.model.beta_mlp.parameters()) + list(self.model.edge_mlp.parameters())
            + [self.model.log_lambda, self.model.beta_logit, self.model.raw_beta_mod]
        }
        opt = torch.optim.Adam([
            {"params": [p for p in self.model.parameters() if id(p) not in skip_ids], "lr": 1e-2},
            {"params": prior_params, "lr": 1e-2, "weight_decay": 1e-3},
            {"params": [p for loc in locals_ for p in loc.values()], "lr": 5e-2},
        ])
        bases = [1e-2, 1e-2, 5e-2]
        norm = sum(st.n_tissue * st.counts_t.shape[1] for st in train)

        self.model.train(True)
        for it in range(self.train_iters):
            _step_lr(opt, bases, it, self.train_iters)
            opt.zero_grad()
            loss = sum(self.model.neg_elbo(st, loc, training=True) for st, loc in zip(train, locals_)) / norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            opt.step()

        self._final_loss = float(loss.detach().cpu())
        self._stage1_locals = locals_
        return self

    def clone_for_mode(self, mode: str) -> "LearnedDeconvolver":
        out = LearnedDeconvolver(self.ref, self.smask, mode, self.train_iters, self.test_iters, self.seed, str(self.device))
        out.node_stats, out.prior_stats, out._final_loss = self.node_stats, self.prior_stats, self._final_loss
        out.model = copy.deepcopy(self.model)
        assert out.model is not None
        out.model.mode = mode
        if self._stage1_locals is not None:
            out._stage1_locals = [{k: v.detach().clone().requires_grad_(True) for k, v in loc.items()} for loc in self._stage1_locals]
        return out

    def fit_stage2_kernel(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        assert self.model is not None and self._stage1_locals is not None
        if self.mode == "none":
            return self

        torch.manual_seed(self.seed + 31)
        ref_eff = (self.model.ref * torch.exp(self.model.gene_eff())[None, :]).detach()
        alpha = torch.exp(self.model.log_alpha_nb).clamp(0.2, 200.0).detach()

        w_somas, ys, log_bgs = [], [], []
        with torch.no_grad():
            for st, loc in zip(train, self._stage1_locals):
                w_post = torch.exp(loc["m"].clamp(-8.0, 6.0))
                p_mix = 0.65 * (w_post / w_post.sum(1, keepdim=True)) + 0.35 * torch.softmax(self.model.prior_mlp(st.prior_feat), dim=1)
                p_concord = torch.sparse.mm(st.adj_gated, torch.sparse.mm(st.adj_gated, p_mix))
                w_somas.append(((p_concord / p_concord.sum(1, keepdim=True)) * torch.exp(st.log_n)[:, None]).detach())

                y_t = torch.exp(loc["v"].clamp(-2.0, 2.0)).detach()
                ys.append(torch.cat([y_t, torch.ones(st.n_all - st.n_tissue, dtype=y_t.dtype, device=y_t.device)]) if st.n_all > st.n_tissue else y_t)
                bg_init = torch.log(0.6 * st.counts_all[st.n_tissue:].mean(0).clamp_min(1e-4)) if st.n_all > st.n_tissue else loc["log_bg"].detach().clone()
                log_bgs.append(bg_init.clone().requires_grad_(True))

        norm = sum(st.n_all * st.counts_t.shape[1] for st in train)

        # Step 2a: global (log_lambda, beta_logit) + ambient log_bg on tissue + glass NB likelihood
        self.model.mode = "global"
        opt_g = torch.optim.Adam([
            {"params": [self.model.log_lambda, self.model.beta_logit], "lr": 3e-2},
            {"params": log_bgs, "lr": 3e-2},
        ])
        for it in range(160):
            _step_lr(opt_g, [3e-2, 3e-2], it, 160)
            opt_g.zero_grad()
            loss = sum(
                -nb_log_prob(st.counts_all, (y[:, None] * (self.model.capture_all(w_s, st) @ ref_eff + torch.exp(lbg)[None])).clamp_min(1e-8), alpha[None]).sum() / norm
                for st, w_s, y, lbg in zip(train, w_somas, ys, log_bgs)
            ) + 0.02 * ((self.model.log_lambda - math.log(70.0)) ** 2)
            loss.backward()
            opt_g.step()

        if self.mode == "global":
            self._final_loss = float(loss.detach().cpu())
            return self

        # Step 2b: histology-conditioned beta_mlp & edge_mlp + pre-activation L2 reg
        self.model.mode = "learned"
        self.model.train(True)
        b0 = float((BETA_MAX * torch.sigmoid(self.model.beta_logit)).detach().cpu())
        net_params = list(self.model.beta_mlp.parameters()) + list(self.model.edge_mlp.parameters())
        opt_l = torch.optim.AdamW([
            {"params": net_params, "lr": 1.2e-2, "weight_decay": 2e-2},
            {"params": [self.model.log_lambda, self.model.beta_logit, self.model.raw_beta_mod], "lr": 4e-3, "weight_decay": 0.0},
            {"params": log_bgs, "lr": 8e-3, "weight_decay": 0.0},
        ])
        for it in range(240):
            _step_lr(opt_l, [1.2e-2, 4e-3, 8e-3], it, 240)
            opt_l.zero_grad()
            loss = 0.0
            for st, w_s, y, lbg in zip(train, w_somas, ys, log_bgs):
                mu = (y[:, None] * (self.model.capture_all(w_s, st) @ ref_eff + torch.exp(lbg)[None])).clamp_min(1e-8)
                nll = -nb_log_prob(st.counts_all, mu, alpha[None]).sum()
                beta_s = self.model.spot_beta(st)
                raw_z = self.model.beta_mlp(st.node_feat).squeeze(-1)
                quiet = torch.as_tensor(st.adj_bleed_sum < 0.05, dtype=beta_s.dtype, device=beta_s.device)
                reg_b = 0.15 * st.counts_t.shape[1] * (quiet * (beta_s - 0.5 * b0).clamp_min(0.0) ** 2).sum()
                reg_pre = 0.008 * st.counts_t.shape[1] * (raw_z ** 2).sum()
                loss = loss + (nll + reg_b + reg_pre) / norm
            loss = loss + 0.02 * ((self.model.log_lambda - math.log(70.0)) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_params, 5.0)
            opt_l.step()

        # Step 2c: post-unmixing recalibration of (log_sigma_n, log_sigma_y)
        norm_t = sum(st.n_tissue * st.counts_t.shape[1] for st in train)
        ref_locals = [{k: v.detach().clone().requires_grad_(True) for k, v in loc.items()} for loc in self._stage1_locals]
        opt_c = torch.optim.Adam([
            {"params": [self.model.log_sigma_n, self.model.log_sigma_y], "lr": 1.5e-2},
            {"params": [loc["m"] for loc in ref_locals] + [loc["v"] for loc in ref_locals], "lr": 2.5e-2},
        ])
        for it in range(60):
            _step_lr(opt_c, [1.5e-2, 2.5e-2], it, 60)
            opt_c.zero_grad()
            (sum(self.model.neg_elbo(st, loc, training=True) for st, loc in zip(train, ref_locals)) / norm_t).backward()
            opt_c.step()

        self._final_loss = float(loss.detach().cpu())
        return self

    def fit(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        return self.fit_stage1(train).fit_stage2_kernel(train)

    def infer(self, st: SlideTensors, n_post: int = 400, ci: float = 0.90) -> dict:
        assert self.model is not None
        torch.manual_seed(self.seed + 7)
        st.to(self.device)
        self._standardize(st)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        loc = _init_local(st)
        opt = torch.optim.Adam(list(loc.values()), lr=5e-2)
        norm = st.n_tissue * st.counts_t.shape[1]
        for it in range(self.test_iters):
            _step_lr(opt, [5e-2], it, self.test_iters)
            opt.zero_grad()
            (self.model.neg_elbo(st, loc, n_mc=2, training=False) / norm).backward()
            opt.step()

        with torch.no_grad():
            m = loc["m"].clamp(-8.0, 6.0)
            s_vi = torch.exp(loc["log_s"]).clamp(1e-4, 2.0)

            w_vi = torch.exp((m[None] + s_vi[None] * torch.randn((n_post, st.n_tissue, m.shape[1]), dtype=m.dtype, device=m.device)).clamp(-8.0, 6.0))
            p_mean = (w_vi / w_vi.sum(2, keepdim=True)).mean(0)
            p_mean = p_mean / p_mean.sum(1, keepdim=True)
            w_mean = p_mean * torch.median(w_vi.sum(2), dim=0).values[:, None]

            cov = self.model.laplace_covariance(st, loc)
            try:
                chol = torch.linalg.cholesky(cov)
            except RuntimeError:
                eigvals, eigvecs = torch.linalg.eigh(cov)
                chol = eigvecs * torch.sqrt(eigvals.clamp_min(1e-6))[:, None, :]

            eps = torch.randn((n_post, st.n_tissue, m.shape[1]), dtype=m.dtype, device=m.device)
            w_samp = torch.exp((m[None] + torch.einsum("sij,nsj->nsi", chol, eps)).clamp(-8.0, 6.0))
            p_sorted, _ = torch.sort(w_samp / w_samp.sum(2, keepdim=True), dim=0)
            win = max(1, int(math.ceil(ci * n_post)))
            best_idx = torch.argmin(p_sorted[win:] - p_sorted[: n_post - win], dim=0)
            s_idx = torch.arange(st.n_tissue, device=m.device)[:, None]
            c_idx = torch.arange(m.shape[1], device=m.device)[None, :]
            p_lo = torch.where(best_idx == 0, torch.zeros_like(p_mean), p_sorted[best_idx, s_idx, c_idx])
            p_hi = p_sorted[best_idx + win, s_idx, c_idx]

            out = {
                "w_mean": w_mean.cpu().numpy(),
                "p_mean": p_mean.cpu().numpy(),
                "p_lo": p_lo.cpu().numpy(),
                "p_hi": p_hi.cpu().numpy(),
                "beta": self.model.spot_beta(st).cpu().numpy().copy(),
                "hyper": {
                    "sigma_n": float(torch.exp(self.model.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX).cpu()),
                    "sigma_y": float(torch.exp(self.model.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX).cpu()),
                    "sigma_graph_mean": float(torch.exp(self.model.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX).mean().cpu()),
                    "kappa": float(torch.exp(self.model.log_kappa).clamp(1.0, 80.0).cpu()),
                    "lambda_um": float(torch.exp(self.model.log_lambda).clamp(30.0, 180.0).cpu()),
                    "beta_global": float((BETA_MAX * torch.sigmoid(self.model.beta_logit)).cpu()),
                    "beta_mod_scale": float(F.softplus(self.model.raw_beta_mod).clamp(0.15, 2.0).cpu()),
                    "final_train_loss": self._final_loss,
                },
            }
        for p_ in self.model.parameters():
            p_.requires_grad_(True)
        return out
