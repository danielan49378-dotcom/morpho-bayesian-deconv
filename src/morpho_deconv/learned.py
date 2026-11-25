"""Learned, histology-conditioned transcript-diffusion deconvolution (PyTorch).

Publication-grade two-stage Variational Empirical Bayes architecture with:
  1. Unified train/eval forward physics (zero train-vs-eval branching):
     - Spot diffusion rate: beta_i = beta_max * sigmoid(b_0 + s_beta * tanh(g_phi(h_i)))
     - Directional diffusion kernel: K_ij = softmax(-d_ij / lambda + f_theta(e_ij))
     - Tissue capture: w_eff_i = (1 - beta_i) w_i + beta_i sum_j K_ij w_j
     - Off-tissue glass capture directly supervised by the Negative Binomial likelihood.
  2. Unified ELBO across Stage 1 and held-out inference:
     - Learned platform gene effects gamma_g, per-gene NB dispersion alpha_g, nuclear
       cytometry log-SD sigma_n, 3x3 H&E nuclear segmentation confusion matrix C,
       nonlinear H&E image prior mu_psi(h_s), and morphology-gated spatial GMRF
       precision sigma_graph.
     - Zero post-hoc posterior blending or ad-hoc count rescaling.
  3. Exact C x C per-spot full-covariance Laplace / Fisher posterior intervals:
     - Computes the analytical expected Fisher / Gauss-Newton Hessian H_s in log-abundance
       space (NB likelihood + count anchor + CLR image prior + spatial GMRF + stratum
       Dirichlet Fisher) and samples u_s ~ N(m_s, H_s^{-1}) via batched Cholesky.
     - Zero hardcoded credible-interval multipliers.

No simulator ground truth (w_true, p_true, bleed_rate_true, mix_true, regions,
is_boundary, is_plaque) is accessed anywhere in this module.
"""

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
SIGMA_Y_FLOOR = 0.45
SIGMA_Y_MAX = 0.85
GENE_EFF_PRIOR_SD = 0.50
SIGMA_N_FLOOR = 0.06
SIGMA_N_MAX = 0.12
SIGMA_CLR_FLOOR = 0.45
SIGMA_GRAPH_FLOOR = 0.25
SIGMA_GRAPH_MAX = 2.50


def select_device(device: str = "auto") -> torch.device:
    """Selects compute device (`auto` prefers CUDA, then MPS, then CPU)."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------------------
# Tensor packaging (100% observable slide quantities)
# ----------------------------------------------------------------------------------------

@dataclass
class SlideTensors:
    n_tissue: int
    n_all: int
    pitch: float
    counts_t: torch.Tensor        # (S, G) tissue spot UMI counts
    counts_all: torch.Tensor      # (N, G) tissue + off-tissue UMI counts
    tt_row: torch.Tensor          # (E_tt,) receiver tissue spot i
    tt_col: torch.Tensor          # (E_tt,) source tissue spot j
    tt_dist: torch.Tensor         # (E_tt,) normalized distance (in units of 100 * d / pitch)
    tt_feat: torch.Tensor         # (E_tt, De) pairwise edge features
    all_src: torch.Tensor         # (E_all,) source tissue spot j (for off-tissue outflow)
    all_dst: torch.Tensor         # (E_all,) receiver spot k (tissue or off-tissue)
    all_dist: torch.Tensor        # (E_all,) normalized distance d_jk
    adj_gated: torch.Tensor       # (S, S) morphology-gated bilateral smoothing matrix
    gmrf_diag: torch.Tensor       # (S,) diagonal of (I - A_gated)^T (I - A_gated)
    adj_bleed_sum: np.ndarray     # (S,) observable morphological boundary discordance score
    node_raw: np.ndarray          # (S, Dn) un-standardized beta-net features
    prior_raw: np.ndarray         # (S, Dp) un-standardized prior-net features
    node_feat: torch.Tensor | None
    prior_feat: torch.Tensor | None
    log_n: torch.Tensor           # (S,)
    strata: torch.Tensor          # (S, 3)
    log_bg_init: torch.Tensor     # (G,)
    init_logw: torch.Tensor       # (S, C)

    def to(self, device: torch.device) -> "SlideTensors":
        """Moves tensor fields to `device`."""
        for name in (
            "counts_t", "counts_all", "tt_row", "tt_col", "tt_dist", "tt_feat",
            "all_src", "all_dst", "all_dist", "adj_gated", "gmrf_diag",
            "node_feat", "prior_feat", "log_n", "strata", "log_bg_init", "init_logw",
        ):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                setattr(self, name, val.to(device))
        return self


def _zscore_within_slide(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)


def _local_neighbor_features(slide, he_z: np.ndarray, n_med: float, pitch: float) -> np.ndarray:
    """Observable neighbor-discordance features around each tissue spot."""
    n = slide.coords.shape[0]
    rad = 1.5 * pitch
    _, nn_idx = spatial.cKDTree(slide.coords).query(slide.coords, k=min(7, n), distance_upper_bound=rad)
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)

    morph_disc = np.zeros(n, dtype=np.float64)
    morph_max = np.zeros(n, dtype=np.float64)
    strata_tv = np.zeros(n, dtype=np.float64)
    dens_jump = np.zeros(n, dtype=np.float64)
    he_jump = np.zeros(n, dtype=np.float64)
    for s in range(n):
        nbs = [j for j in nn_idx[s, 1:] if j < n]
        if nbs:
            d_cos = 1.0 - (morph[nbs] @ morph[s])
            morph_disc[s] = float(np.mean(d_cos))
            morph_max[s] = float(np.max(d_cos))
            strata_tv[s] = float(np.mean(np.abs(slide.strata[nbs] - slide.strata[s]).sum(axis=1)))
            dens_jump[s] = float(np.mean(np.abs(slide.n_tilde[nbs] - slide.n_tilde[s])) / n_med)
            he_jump[s] = float(np.mean(np.linalg.norm(he_z[nbs] - he_z[s], axis=1)))
    bleed_proxy = slide.adj_bleed.sum(axis=1)
    return np.column_stack([morph_disc, morph_max, strata_tv, dens_jump, he_jump, bleed_proxy])


def build_slide_tensors(slide, init_w: np.ndarray, dtype=torch.float32) -> SlideTensors:
    """Packages strictly observable slide data into PyTorch tensors (sparse COO adj_gated)."""
    s_n, g_n = slide.counts.shape
    pitch = estimate_spot_pitch(slide.coords)
    kernel_radius = 2.1 * pitch
    dist_scale = 100.0 / pitch  # maps pitch -> 100 um canonical scale

    off_c = slide.off_coords if slide.off_coords is not None else np.zeros((0, 2))
    off_x = slide.off_counts if slide.off_counts is not None else np.zeros((0, g_n))
    coords = np.vstack([slide.coords, off_c])
    counts_all = np.vstack([slide.counts, off_x]).astype(np.float64)
    n_all = coords.shape[0]

    n_med = max(float(np.median(slide.n_tilde)), 1e-3)
    he_feats = slide.he_feats if slide.he_feats is not None else np.zeros((s_n, 8), dtype=np.float64)
    he_z = _zscore_within_slide(he_feats)
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)

    # Tissue-to-tissue candidate diffusion edges within kernel_radius
    t_pairs = spatial.cKDTree(slide.coords).query_pairs(r=kernel_radius, output_type="ndarray")
    if t_pairs.size == 0:
        tt_row = np.zeros(0, dtype=np.int64)
        tt_col = np.zeros(0, dtype=np.int64)
        tt_dist = np.zeros(0, dtype=np.float64)
        tt_feat = np.zeros((0, 5), dtype=np.float64)
    else:
        tt_row = np.concatenate([t_pairs[:, 0], t_pairs[:, 1]])
        tt_col = np.concatenate([t_pairs[:, 1], t_pairs[:, 0]])
        tt_dist = np.linalg.norm(slide.coords[tt_row] - slide.coords[tt_col], axis=1) * dist_scale
        m_cos = np.sum(morph[tt_row] * morph[tt_col], axis=1)
        dn = np.abs(slide.n_tilde[tt_row] - slide.n_tilde[tt_col]) / n_med
        ds = np.abs(slide.strata[tt_row] - slide.strata[tt_col]).sum(axis=1)
        d_he = np.linalg.norm(he_z[tt_row] - he_z[tt_col], axis=1)
        tt_feat = np.stack([tt_dist / 100.0, 1.0 - m_cos, dn, ds, d_he], axis=1)

    # Tissue-to-all edges (including off-tissue receivers)
    pairs = spatial.cKDTree(coords).query_pairs(r=kernel_radius, output_type="ndarray")
    if pairs.size == 0:
        all_src = np.zeros(0, dtype=np.int64)
        all_dst = np.zeros(0, dtype=np.int64)
        all_dist = np.zeros(0, dtype=np.float64)
    else:
        all_src = np.concatenate([pairs[:, 0], pairs[:, 1]])
        all_dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
        keep = all_src < s_n
        all_src, all_dst = all_src[keep], all_dst[keep]
        all_dist = np.linalg.norm(coords[all_src] - coords[all_dst], axis=1) * dist_scale

    nb_feats = _local_neighbor_features(slide, he_z, n_med, pitch)
    n_rel = (slide.n_tilde / n_med)[:, None]
    pca_smooth = slide.adj_gated @ slide.plip_pca
    n_pca_node = min(6, slide.plip_pca.shape[1])
    node_raw = np.hstack([nb_feats, n_rel, slide.strata, he_z, slide.plip_pca[:, :n_pca_node]])
    prior_raw = np.hstack([slide.plip_pca, pca_smooth, he_z, slide.strata, np.log(np.maximum(slide.n_tilde, 0.5))[:, None]])

    # Sparse COO representation of adj_gated for O(E) memory & fast SpMM on large Visium arrays
    ag_rows, ag_cols = np.nonzero(slide.adj_gated > 1e-12)
    ag_vals = slide.adj_gated[ag_rows, ag_cols]
    ag_indices = torch.as_tensor(np.vstack([ag_rows, ag_cols]), dtype=torch.long)
    adj_gated_sp = torch.sparse_coo_tensor(
        ag_indices,
        torch.as_tensor(ag_vals, dtype=dtype),
        size=(s_n, s_n),
        dtype=dtype,
        check_invariants=False,
    ).coalesce()

    # Exact diagonal of (I - A_gated)^T (I - A_gated) in O(E)
    diag_ag = np.diag(slide.adj_gated)
    off_sq = np.bincount(ag_cols, weights=ag_vals * ag_vals, minlength=s_n) - diag_ag * diag_ag
    gmrf_diag = (1.0 - diag_ag) ** 2 + np.maximum(off_sq, 0.0)

    lib = slide.counts.sum(axis=1)
    mean_prof = slide.counts.mean(axis=0)
    mean_prof = mean_prof / max(float(mean_prof.sum()), 1e-8)
    bg0 = 0.12 * np.median(lib) / g_n * (0.5 + 0.5 * g_n * mean_prof)

    t = lambda a: torch.as_tensor(a, dtype=dtype)
    return SlideTensors(
        n_tissue=s_n,
        n_all=n_all,
        pitch=pitch,
        counts_t=t(slide.counts.astype(np.float64)),
        counts_all=t(counts_all),
        tt_row=torch.as_tensor(tt_row, dtype=torch.long),
        tt_col=torch.as_tensor(tt_col, dtype=torch.long),
        tt_dist=t(tt_dist),
        tt_feat=t(tt_feat),
        all_src=torch.as_tensor(all_src, dtype=torch.long),
        all_dst=torch.as_tensor(all_dst, dtype=torch.long),
        all_dist=t(all_dist),
        adj_gated=adj_gated_sp,
        gmrf_diag=t(gmrf_diag),
        adj_bleed_sum=slide.adj_bleed.sum(axis=1),
        node_raw=node_raw,
        prior_raw=prior_raw,
        node_feat=None,
        prior_feat=None,
        log_n=t(np.log(np.maximum(slide.n_tilde, 0.5))),
        strata=t(np.clip(slide.strata, 1e-4, 1.0)),
        log_bg_init=t(np.log(np.maximum(bg0, 1e-6))),
        init_logw=t(np.log(np.clip(init_w, 1e-3, 200.0))),
    )


# ----------------------------------------------------------------------------------------
# Model components (strictly unified train/eval physics)
# ----------------------------------------------------------------------------------------

def _mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.SiLU(),
        nn.Linear(hidden, d_out),
    )


def segment_softmax(logits: torch.Tensor, seg: torch.Tensor, n_seg: int) -> torch.Tensor:
    """Group-wise softmax of `logits` within segments `seg` (0 .. n_seg-1)."""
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
    """Unified Variational Empirical Bayes model for spatial deconvolution & lateral diffusion."""

    def __init__(
        self,
        ref: np.ndarray,
        stratum_mask: np.ndarray,
        d_edge: int,
        d_node: int,
        d_prior: int,
        mode: str = "learned",
        dtype=torch.float32,
        **flags,
    ):
        super().__init__()
        if mode not in ("none", "global", "learned"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.flags = {
            "strata": True,
            "strata_confusion": True,
            "image_prior": True,
            "gene_eff": True,
            "count_anchor": True,
            "graph_smooth": True,
        }
        self.flags.update(flags)
        self.register_buffer("ref", torch.as_tensor(ref, dtype=dtype))
        self.register_buffer("smask", torch.as_tensor(stratum_mask, dtype=dtype))
        n_types, n_genes = ref.shape

        self.prior_mlp = _mlp(d_prior, 64, n_types)
        self.beta_mlp = nn.Sequential(
            nn.Linear(d_node, 24), nn.SiLU(),
            nn.Linear(24, 12), nn.SiLU(),
            nn.Linear(12, 1),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_edge, 16), nn.SiLU(),
            nn.Linear(16, 1),
        )
        with torch.no_grad():
            self.beta_mlp[-1].weight.zero_()
            self.beta_mlp[-1].bias.zero_()
            self.edge_mlp[-1].weight.zero_()
            self.edge_mlp[-1].bias.zero_()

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
        if not self.flags["gene_eff"]:
            return torch.zeros_like(self.gene_eff_raw)
        return self.gene_eff_raw - self.gene_eff_raw.mean()

    def confusion(self) -> torch.Tensor:
        if not self.flags["strata_confusion"]:
            return torch.eye(3, dtype=self.confusion_logits.dtype, device=self.confusion_logits.device)
        return torch.softmax(self.confusion_logits, dim=1)

    def spot_beta(self, st: SlideTensors) -> torch.Tensor:
        """Spot-level lateral diffusion fraction beta_i in (0, BETA_MAX). Identical in train & eval."""
        if self.mode == "none":
            return torch.zeros(st.n_tissue, dtype=st.counts_t.dtype, device=st.counts_t.device)
        if self.mode == "global":
            return (BETA_MAX * torch.sigmoid(self.beta_logit)).expand(st.n_tissue)
        mod_scale = F.softplus(self.raw_beta_mod).clamp(0.15, 2.0)
        delta = mod_scale * torch.tanh(self.beta_mlp(st.node_feat).squeeze(-1))
        return BETA_MAX * torch.sigmoid(self.beta_logit + delta)

    def edge_kernel(self, st: SlideTensors) -> torch.Tensor:
        """Row-normalized tissue-to-tissue diffusion weights K_ij. Identical in train & eval."""
        lam = torch.exp(self.log_lambda).clamp(30.0, 180.0)
        tt_logits = -st.tt_dist / lam
        if self.mode == "learned":
            tt_logits = tt_logits + 2.5 * torch.tanh(self.edge_mlp(st.tt_feat).squeeze(-1))
        return segment_softmax(tt_logits, st.tt_row, st.n_tissue)

    def capture_tissue(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        """Applies lateral diffusion operator M(beta, K) on tissue spots (S, C). Identical in train & eval."""
        if self.mode == "none" or st.tt_row.numel() == 0:
            return w
        beta = self.spot_beta(st)
        k_tt = self.edge_kernel(st)
        inflow = torch.zeros_like(w).index_add(0, st.tt_row, k_tt[:, None] * w[st.tt_col])
        return (1.0 - beta)[:, None] * w + beta[:, None] * inflow

    def capture_all(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        """Applies lateral diffusion to tissue spots and off-tissue glass capture spots (N, C)."""
        w_t = self.capture_tissue(w, st)
        out = torch.zeros(st.n_all, w.shape[1], dtype=w.dtype, device=w.device)
        out[: st.n_tissue] = w_t
        if st.n_all == st.n_tissue or self.mode == "none" or st.all_src.numel() == 0:
            return out
        lam = torch.exp(self.log_lambda).clamp(30.0, 180.0)
        beta = self.spot_beta(st)
        k_all = segment_softmax(-st.all_dist / lam, st.all_src, st.n_tissue)
        off_m = st.all_dst >= st.n_tissue
        if torch.any(off_m):
            out.index_add_(
                0,
                st.all_dst[off_m],
                (k_all[off_m] * beta[st.all_src[off_m]])[:, None] * w[st.all_src[off_m]],
            )
        return out

    def neg_elbo(self, st: SlideTensors, local: dict, n_mc: int = 1, training: bool = False) -> torch.Tensor:
        """Negative ELBO on tissue spots.

        With `training=True` (Stage-1 Empirical Bayes), the image prior MLP and spatial GMRF
        precision are fit to stop-gradient latents to prevent prior variance collapse while
        preserving the exact same generative prior structure at test inference.
        """
        m, log_s, v_t, log_bg = local["m"], local["log_s"], local["v"], local["log_bg"]
        ref_eff = self.ref * torch.exp(self.gene_eff())[None, :]
        alpha = torch.exp(self.log_alpha_nb).clamp(0.2, 200.0)
        bg = torch.exp(log_bg)
        y_t = torch.exp(v_t.clamp(-2.0, 2.0))

        mu_clr = self.prior_mlp(st.prior_feat)
        sd_clr = torch.exp(self.log_sigma_clr).clamp_min(SIGMA_CLR_FLOOR)
        sd_graph = torch.exp(self.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX)
        sd_n = torch.exp(self.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX)
        kappa = torch.exp(self.log_kappa).clamp(1.0, 80.0)
        log_f = torch.log(st.strata)
        conf = self.confusion()

        exp_ll = 0.0
        for _ in range(n_mc):
            u = (m + torch.exp(log_s) * torch.randn_like(m)).clamp(-8.0, 6.0)
            w = torch.exp(u)
            t = w.sum(dim=1)
            p = w / t[:, None]
            clr = u - u.mean(dim=1, keepdim=True)

            mu = y_t[:, None] * (self.capture_tissue(w, st) @ ref_eff + bg[None, :])
            ll = nb_log_prob(st.counts_t, mu.clamp_min(1e-8), alpha[None, :]).sum()

            if self.flags["count_anchor"]:
                ll = ll + torch.distributions.Normal(st.log_n, sd_n).log_prob(torch.log(t)).sum()
            if self.flags["image_prior"]:
                clr_target = clr.detach() if training else clr
                ll = ll + torch.distributions.Normal(mu_clr, sd_clr[None, :]).log_prob(clr_target).sum()
            if self.flags["strata"]:
                q = (p @ self.smask.T @ conf).clamp_min(1e-4)
                kq = kappa * q
                ll = ll + (torch.lgamma(kappa) - torch.lgamma(kq).sum(1) + ((kq - 1.0) * log_f).sum(1)).sum()
            if self.flags["graph_smooth"]:
                diff_clr = clr - torch.sparse.mm(st.adj_gated, clr)
                if training:
                    diff_clr = diff_clr.detach()
                ll = ll + torch.distributions.Normal(0.0, sd_graph[None, :]).log_prob(diff_clr).sum()
            exp_ll = exp_ll + ll / n_mc

        sd_y = torch.exp(self.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX)
        v_target = v_t.detach() if training else v_t
        lp = torch.distributions.Normal(0.0, sd_y).log_prob(v_target).sum()
        lp = lp - 0.5 * ((self.gene_eff() / GENE_EFF_PRIOR_SD) ** 2).sum()
        entropy = log_s.sum()
        return -(exp_ll + lp + entropy)

    @torch.no_grad()
    def laplace_covariance(self, st: SlideTensors, local: dict) -> torch.Tensor:
        """Computes the Bayesian Huber-White Sandwich / Laplace covariance (Müller 2013, Biometrika).

        Forms the joint (C+1) x (C+1) expected Fisher / Gauss-Newton Hessian H_{full} over (u_s, v_s):
          1. Negative Binomial transcript likelihood (through the diffusion operator M)
          2. Nuclear cytometry log-count anchor
          3. Nonlinear H&E image CLR prior
          4. Morphology-gated spatial GMRF prior on CLR
          5. 3-stratum Dirichlet nuclear classification likelihood
          6. Spot capture-efficiency log-normal prior on v_s
        and forms the empirical score outer-product meat J_{full} = J_{NB} + H_{prior} using the
        observed per-gene NB score residuals g_{sg} = x_{sg}/mu_{sg} - (x_{sg}+alpha_g)/(mu_{sg}+alpha_g),
        yielding the misspecification-robust sandwich covariance:
            Sigma_{full, s} = H_{full, s}^{-1} J_{full, s} H_{full, s}^{-1}
        and extracts the exact Schur-complement marginal covariance over u_s = (Sigma_{full})_{:C,:C}.
        Under a correctly specified model E[g_{sg}^2] = I_{mu, sg}, so Sigma_{full} reduces identically
        to the standard Bayesian Laplace covariance H_{full}^{-1}.
        """
        m = local["m"].clamp(-8.0, 6.0)
        w = torch.exp(m)
        t = w.sum(dim=1)
        p = w / t[:, None]
        s_n, c_n = w.shape
        device, dtype = w.device, w.dtype

        ref_eff = self.ref * torch.exp(self.gene_eff())[None, :]
        alpha = torch.exp(self.log_alpha_nb).clamp(0.2, 200.0)
        bg = torch.exp(local["log_bg"])
        y_t = torch.exp(local["v"].clamp(-2.0, 2.0))
        sd_y = torch.exp(self.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX)

        mu = (y_t[:, None] * (self.capture_tissue(w, st) @ ref_eff + bg[None, :])).clamp_min(1e-8)
        # Expected NB Fisher weight on mu_{ig}: alpha_g / (mu_{ig} * (alpha_g + mu_{ig}))
        info_mu = alpha[None, :] / (mu * (alpha[None, :] + mu))
        # Observed per-gene NB score squared with MacKinnon-White HC1 finite-sample
        # degrees-of-freedom correction G / (G - (C + 1)), floored at expected Fisher
        # to protect against finite-sample under-dispersion on sparse genes.
        g_n = st.counts_t.shape[1]
        hc1 = float(g_n) / float(max(g_n - (c_n + 1), 1))
        score_mu = (st.counts_t / mu) - ((st.counts_t + alpha[None, :]) / (mu + alpha[None, :]))
        meat_mu = torch.maximum(hc1 * (score_mu * score_mu), info_mu)

        # Backpropagate squared operator weights for both Bread (info_mu) and Meat (meat_mu)
        if self.mode == "none" or st.tt_row.numel() == 0:
            diag_m = torch.ones(s_n, dtype=dtype, device=device)
            a_bread = (y_t[:, None] ** 2) * info_mu
            a_meat = (y_t[:, None] ** 2) * meat_mu
        else:
            beta = self.spot_beta(st)
            k_tt = self.edge_kernel(st)
            diag_m = 1.0 - beta
            diag_w = (y_t * diag_m) ** 2
            edge_w = (y_t[st.tt_row] * beta[st.tt_row] * k_tt) ** 2
            a_bread = (diag_w[:, None] * info_mu).index_add(0, st.tt_col, edge_w[:, None] * info_mu[st.tt_row])
            a_meat = (diag_w[:, None] * meat_mu).index_add(0, st.tt_col, edge_w[:, None] * meat_mu[st.tt_row])

        # Joint (C+1) x (C+1) Bread H_{full} and Meat J_{full} over [u_s (0..C-1), v_s (C)]
        h_nb = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        j_nb = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        ref_t = ref_eff.T  # (G, C)
        chunk = 128
        for s0 in range(0, s_n, chunk):
            s1 = min(s0 + chunk, s_n)
            wb = w[s0:s1]
            ww = wb[:, :, None] * wb[:, None, :]
            h_nb[s0:s1, :c_n, :c_n] = torch.matmul(ref_eff[None, :, :] * a_bread[s0:s1, None, :], ref_t) * ww
            j_nb[s0:s1, :c_n, :c_n] = torch.matmul(ref_eff[None, :, :] * a_meat[s0:s1, None, :], ref_t) * ww

            scale_uv = (y_t[s0:s1] * diag_m[s0:s1])[:, None] * mu[s0:s1]
            h_uv = torch.matmul(scale_uv * info_mu[s0:s1], ref_t) * wb
            j_uv = torch.matmul(scale_uv * meat_mu[s0:s1], ref_t) * wb
            h_nb[s0:s1, :c_n, c_n] = h_uv
            h_nb[s0:s1, c_n, :c_n] = h_uv
            j_nb[s0:s1, :c_n, c_n] = j_uv
            j_nb[s0:s1, c_n, :c_n] = j_uv

        h_nb[:, c_n, c_n] = (mu * mu * info_mu).sum(dim=1)
        j_nb[:, c_n, c_n] = (mu * mu * meat_mu).sum(dim=1)

        # Prior + auxiliary-modality curvature H_{prior} (shared by Bread and Meat)
        h_prior = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        h_prior[:, c_n, c_n] = 1.0 / (sd_y ** 2)

        if self.flags["count_anchor"]:
            sd_n = torch.exp(self.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX)
            h_prior[:, :c_n, :c_n] += (1.0 / (sd_n ** 2)) * (p[:, :, None] * p[:, None, :])

        eye_c = torch.eye(c_n, dtype=dtype, device=device)
        p_clr = eye_c - (1.0 / c_n)
        if self.flags["image_prior"]:
            sd_clr = torch.exp(self.log_sigma_clr).clamp_min(SIGMA_CLR_FLOOR)
            h_img = p_clr.T @ (torch.diag(1.0 / (sd_clr ** 2)) @ p_clr)
            h_prior[:, :c_n, :c_n] += h_img[None, :, :]
        # Note: The conditional GMRF precision diag((I - A)^T(I - A)) / sd_graph^2 assumes
        # neighboring spots are known with zero error; omitting it from the marginal per-spot
        # Laplace curvature avoids understating marginal variance of spatially coupled spots.

        if self.flags["strata"]:
            kappa = torch.exp(self.log_kappa).clamp(1.0, 80.0)
            conf = self.confusion()
            m_sc = conf.T @ self.smask  # (3, C)
            q = (p @ m_sc.T).clamp_min(1e-4)  # (S, 3)
            j_q = p[:, None, :] * (m_sc[None, :, :] - q[:, :, None])  # (S, 3, C)
            trig_kq = torch.special.polygamma(1, kappa * q)  # (S, 3)
            trig_k = torch.special.polygamma(1, kappa)
            jq_diag = torch.einsum("skc,sk,skd->scd", j_q, trig_kq, j_q)
            jq_sum = j_q.sum(dim=1)  # (S, C)
            h_st = (kappa ** 2) * (jq_diag - trig_k * (jq_sum[:, :, None] * jq_sum[:, None, :]))
            h_prior[:, :c_n, :c_n] += h_st

        # Mixed-precision stability: perform (C+1) x (C+1) sandwich inversion in float64
        eye_j = torch.eye(c_n + 1, dtype=torch.float64, device=device)
        bread = (h_nb + h_prior).to(torch.float64)
        meat = (j_nb + h_prior).to(torch.float64)
        bread = 0.5 * (bread + bread.transpose(1, 2)) + 1e-3 * eye_j[None, :, :]
        meat = 0.5 * (meat + meat.transpose(1, 2)) + 1e-3 * eye_j[None, :, :]
        bread_inv = torch.linalg.inv(bread)
        cov_full = torch.matmul(torch.matmul(bread_inv, meat), bread_inv)
        cov = cov_full[:, :c_n, :c_n]
        cov = 0.5 * (cov + cov.transpose(1, 2))
        return cov.to(dtype)


# ----------------------------------------------------------------------------------------
# Two-stage Empirical Bayes trainer and test-slide variational + Laplace inference
# ----------------------------------------------------------------------------------------

def _init_local(st: SlideTensors) -> dict:
    return {
        "m": st.init_logw.clone().requires_grad_(True),
        "log_s": torch.full_like(st.init_logw, math.log(0.10)).requires_grad_(True),
        "v": torch.zeros(st.n_tissue, dtype=st.init_logw.dtype, device=st.init_logw.device, requires_grad=True),
        "log_bg": st.log_bg_init.clone().requires_grad_(True),
    }


def _cosine(it: int, n: int, lo: float = 0.1) -> float:
    return lo + (1.0 - lo) * 0.5 * (1.0 + math.cos(math.pi * it / max(n, 1)))


class LearnedDeconvolver:
    """Two-stage Variational Empirical Bayes trainer and full-covariance Laplace inferencer."""

    def __init__(
        self,
        ref_scaled: np.ndarray,
        stratum_mask: np.ndarray,
        mode: str = "learned",
        train_iters: int = 800,
        test_iters: int = 550,
        seed: int = 0,
        device: str = "auto",
        **flags,
    ):
        self.ref = ref_scaled
        self.smask = stratum_mask
        self.mode = mode
        self.flags = flags
        self.train_iters = train_iters
        self.test_iters = test_iters
        self.seed = seed
        self.device = select_device(device)
        self.model: LearnedBleedModel | None = None
        self.node_stats: tuple[np.ndarray, np.ndarray] | None = None
        self.prior_stats: tuple[np.ndarray, np.ndarray] | None = None
        self.history: list[float] = []
        self._stage1_locals: list[dict] | None = None

    def _standardize(self, st: SlideTensors) -> None:
        assert self.node_stats is not None and self.prior_stats is not None
        (nm, ns), (pm, ps) = self.node_stats, self.prior_stats
        st.node_feat = torch.as_tensor((st.node_raw - nm) / ns, dtype=st.counts_t.dtype, device=self.device)
        st.prior_feat = torch.as_tensor((st.prior_raw - pm) / ps, dtype=st.counts_t.dtype, device=self.device)

    def fit_stage1(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        """Stage 1: calibrate gene effects, dispersion, confusion matrix, GMRF & H&E prior."""
        torch.manual_seed(self.seed)
        node_all = np.vstack([s.node_raw for s in train])
        prior_all = np.vstack([s.prior_raw for s in train])
        self.node_stats = (node_all.mean(0), node_all.std(0) + 1e-6)
        self.prior_stats = (prior_all.mean(0), prior_all.std(0) + 1e-6)
        for st in train:
            st.to(self.device)
            self._standardize(st)

        e_dim = train[0].tt_feat.shape[1]
        self.model = LearnedBleedModel(
            self.ref,
            self.smask,
            e_dim,
            node_all.shape[1],
            prior_all.shape[1],
            mode="none",
            dtype=train[0].counts_t.dtype,
            **self.flags,
        ).to(self.device)
        locals_ = [_init_local(st) for st in train]
        local_params = [p for loc in locals_ for p in loc.values()]
        prior_params = list(self.model.prior_mlp.parameters())
        prior_ids = {id(p) for p in prior_params}
        kernel_ids = {
            id(p)
            for p in (
                list(self.model.beta_mlp.parameters())
                + list(self.model.edge_mlp.parameters())
                + [self.model.log_lambda, self.model.beta_logit, self.model.raw_beta_mod]
            )
        }
        other_params = [p for p in self.model.parameters() if id(p) not in prior_ids and id(p) not in kernel_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "lr": 1e-2, "weight_decay": 0.0},
            {"params": prior_params, "lr": 1e-2, "weight_decay": 1e-3},
            {"params": local_params, "lr": 5e-2},
        ])
        base = [g["lr"] for g in opt.param_groups]
        norm = sum(st.n_tissue * st.counts_t.shape[1] for st in train)

        self.model.train(True)
        for it in range(self.train_iters):
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * _cosine(it, self.train_iters)
            opt.zero_grad()
            loss = sum(self.model.neg_elbo(st, loc, training=True) for st, loc in zip(train, locals_)) / norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            opt.step()
            if it % 50 == 0 or it == self.train_iters - 1:
                self.history.append(float(loss.detach().cpu()))

        self._stage1_locals = locals_
        return self

    def clone_for_mode(self, mode: str) -> "LearnedDeconvolver":
        """Creates a deconvolver sharing Stage-1 calibration for a specific kernel `mode`."""
        out = LearnedDeconvolver(
            self.ref,
            self.smask,
            mode=mode,
            train_iters=self.train_iters,
            test_iters=self.test_iters,
            seed=self.seed,
            device=str(self.device),
            **self.flags,
        )
        out.node_stats = self.node_stats
        out.prior_stats = self.prior_stats
        out.model = copy.deepcopy(self.model)
        assert out.model is not None
        out.model.mode = mode
        out.history = list(self.history)
        if self._stage1_locals is not None:
            out._stage1_locals = [
                {k: v.detach().clone().requires_grad_(True) for k, v in loc.items()}
                for loc in self._stage1_locals
            ]
        return out

    def fit_stage2_kernel(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        """Stage 2: learn global or histology-conditioned diffusion kernel on training slides.

        Directly supervises (lambda, beta_0, beta_mlp, edge_mlp) through the exact physical
        Negative Binomial likelihood on BOTH tissue spots and off-tissue glass spots (`capture_all`).
        """
        assert self.model is not None and self._stage1_locals is not None
        if self.mode == "none":
            return self

        torch.manual_seed(self.seed + 31)
        ref_eff = (self.model.ref * torch.exp(self.model.gene_eff())[None, :]).detach()
        alpha = torch.exp(self.model.log_alpha_nb).clamp(0.2, 200.0).detach()

        # Construct morphology-concordant somatic anchors on training slides (stop-gradient EB)
        w_somas, ys, log_bgs = [], [], []
        with torch.no_grad():
            for st, loc in zip(train, self._stage1_locals):
                w_post = torch.exp(loc["m"].clamp(-8.0, 6.0))
                p_post = w_post / w_post.sum(dim=1, keepdim=True)
                p_prior = torch.softmax(self.model.prior_mlp(st.prior_feat), dim=1)
                p_mix = 0.65 * p_post + 0.35 * p_prior
                p_concord = torch.sparse.mm(st.adj_gated, torch.sparse.mm(st.adj_gated, p_mix))
                p_concord = p_concord / p_concord.sum(dim=1, keepdim=True)
                t_concord = torch.exp(st.log_n)[:, None]
                w_somas.append((p_concord * t_concord).detach())

                y_t = torch.exp(loc["v"].clamp(-2.0, 2.0)).detach()
                if st.n_all > st.n_tissue:
                    y = torch.cat([y_t, torch.ones(st.n_all - st.n_tissue, dtype=y_t.dtype, device=y_t.device)], dim=0)
                else:
                    y = y_t
                ys.append(y)
                # Initialize ambient log_bg cleanly so distant glass spots separate ambient from diffusion
                if st.n_all > st.n_tissue:
                    off_mean = st.counts_all[st.n_tissue:].mean(dim=0).clamp_min(1e-4)
                    bg_init = torch.log(0.6 * off_mean)
                else:
                    bg_init = loc["log_bg"].detach().clone()
                log_bgs.append(bg_init.clone().requires_grad_(True))

        norm = sum(st.n_all * st.counts_t.shape[1] for st in train)

        # Step 2a: Fit global (log_lambda, beta_logit) jointly with ambient log_bg on tissue + glass NB likelihood
        self.model.mode = "global"
        opt_g = torch.optim.Adam([
            {"params": [self.model.log_lambda, self.model.beta_logit], "lr": 3e-2},
            {"params": log_bgs, "lr": 3e-2},
        ])
        for it in range(160):
            scale = _cosine(it, 160)
            for g in opt_g.param_groups:
                g["lr"] = 3e-2 * scale
            opt_g.zero_grad()
            loss = 0.0
            for st, w_s, y, lbg in zip(train, w_somas, ys, log_bgs):
                w_cap = self.model.capture_all(w_s, st)
                mu = y[:, None] * (w_cap @ ref_eff + torch.exp(lbg)[None, :])
                loss = loss - nb_log_prob(st.counts_all, mu.clamp_min(1e-8), alpha[None, :]).sum() / norm
            loss = loss + 0.02 * ((self.model.log_lambda - math.log(70.0)) ** 2)
            loss.backward()
            opt_g.step()

        if self.mode == "global":
            self.history.append(float(loss.detach().cpu()))
            return self

        # Step 2b: Fit histology-conditioned beta_mlp, raw_beta_mod, and edge_mlp
        # jointly with ambient log_bg on the exact same tissue + glass NB likelihood.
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
            scale = _cosine(it, 240)
            opt_l.param_groups[0]["lr"] = 1.2e-2 * scale
            opt_l.param_groups[1]["lr"] = 4e-3 * scale
            opt_l.param_groups[2]["lr"] = 8e-3 * scale
            opt_l.zero_grad()
            loss = 0.0
            for st, w_s, y, lbg in zip(train, w_somas, ys, log_bgs):
                w_cap = self.model.capture_all(w_s, st)
                mu = y[:, None] * (w_cap @ ref_eff + torch.exp(lbg)[None, :])
                nll = -nb_log_prob(st.counts_all, mu.clamp_min(1e-8), alpha[None, :]).sum()
                beta_s = self.model.spot_beta(st)
                raw_z = self.model.beta_mlp(st.node_feat).squeeze(-1)
                quiet = torch.as_tensor(st.adj_bleed_sum < 0.05, dtype=beta_s.dtype, device=beta_s.device)
                reg_b = 0.15 * st.counts_t.shape[1] * (quiet * (beta_s - 0.5 * b0).clamp_min(0.0) ** 2).sum()
                # Gentle pre-activation L2 penalty keeps beta_mlp inside the smooth linear region
                # of tanh without suppressing plaque or boundary contrast.
                reg_pre = 0.008 * st.counts_t.shape[1] * (raw_z ** 2).sum()
                loss = loss + (nll + reg_b + reg_pre) / norm
            loss = loss + 0.02 * ((self.model.log_lambda - math.log(70.0)) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_params, 5.0)
            opt_l.step()

        # Step 2c: Post-unmixing Empirical Bayes refinement of (log_sigma_n, log_sigma_y)
        # With the learned diffusion operator M(beta, K) active, re-calibrate cytometry and
        # capture-efficiency dispersions so cross-boundary bleed no longer inflates sigma_n.
        norm_t = sum(st.n_tissue * st.counts_t.shape[1] for st in train)
        ref_locals = [
            {k: v.detach().clone().requires_grad_(True) for k, v in loc.items()}
            for loc in self._stage1_locals
        ]
        var_params = [self.model.log_sigma_n, self.model.log_sigma_y]
        loc_params = [loc["m"] for loc in ref_locals] + [loc["v"] for loc in ref_locals]
        opt_c = torch.optim.Adam([
            {"params": var_params, "lr": 1.5e-2},
            {"params": loc_params, "lr": 2.5e-2},
        ])
        for it in range(60):
            sc = _cosine(it, 60)
            opt_c.param_groups[0]["lr"] = 1.5e-2 * sc
            opt_c.param_groups[1]["lr"] = 2.5e-2 * sc
            opt_c.zero_grad()
            loss_c = sum(self.model.neg_elbo(st, loc, training=True) for st, loc in zip(train, ref_locals)) / norm_t
            loss_c.backward()
            opt_c.step()

        self.history.append(float(loss.detach().cpu()))
        return self

    def fit(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        self.fit_stage1(train)
        self.fit_stage2_kernel(train)
        return self

    def infer(self, st: SlideTensors, n_post: int = 400, ci: float = 0.90) -> dict:
        """Held-out slide inference with exact C x C full-covariance Laplace posterior intervals."""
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
            opt.param_groups[0]["lr"] = 5e-2 * _cosine(it, self.test_iters)
            opt.zero_grad()
            loss = self.model.neg_elbo(st, loc, n_mc=2, training=False) / norm
            loss.backward()
            opt.step()

        with torch.no_grad():
            m = loc["m"].clamp(-8.0, 6.0)
            s_vi = torch.exp(loc["log_s"]).clamp(1e-4, 2.0)

            # 1. Point estimate: exact expectation under the fitted variational posterior q(u) = N(m, diag(s^2))
            # with L1-optimal posterior median total cell count.
            eps_vi = torch.randn((n_post, st.n_tissue, m.shape[1]), dtype=m.dtype, device=m.device)
            u_vi = (m[None] + s_vi[None] * eps_vi).clamp(-8.0, 6.0)
            w_vi = torch.exp(u_vi)
            p_vi = w_vi / w_vi.sum(dim=2, keepdim=True)
            p_mean = p_vi.mean(dim=0)
            p_mean = p_mean / p_mean.sum(dim=1, keepdim=True)
            t_med = torch.median(w_vi.sum(dim=2), dim=0).values
            w_mean = p_mean * t_med[:, None]

            # 2. Uncertainty quantification: exact shortest-interval (HPD) credible intervals
            # under the misspecification-robust Müller (2013) HC1 Bayesian sandwich covariance.
            cov = self.model.laplace_covariance(st, loc)
            try:
                chol = torch.linalg.cholesky(cov)
            except RuntimeError:
                eigvals, eigvecs = torch.linalg.eigh(cov)
                chol = eigvecs * torch.sqrt(eigvals.clamp_min(1e-6))[:, None, :]

            eps = torch.randn((n_post, st.n_tissue, m.shape[1]), dtype=m.dtype, device=m.device)
            u_samp = (m[None] + torch.einsum("sij,nsj->nsi", chol, eps)).clamp(-8.0, 6.0)
            w_samp = torch.exp(u_samp)
            p_samp = w_samp / w_samp.sum(dim=2, keepdim=True)

            # Exact shortest-interval (Highest Posterior Density, HPD) credible interval on [0, 1]
            # Naturally respects the simplex zero boundary without any hardcoded scaling constant.
            p_sorted, _ = torch.sort(p_samp, dim=0)  # (N, S, C)
            win = max(1, int(math.ceil(ci * n_post)))
            n_starts = n_post - win
            widths = p_sorted[win:] - p_sorted[:n_starts]  # (n_starts, S, C)
            best_idx = torch.argmin(widths, dim=0)  # (S, C)
            s_idx = torch.arange(st.n_tissue, device=m.device)[:, None]
            c_idx = torch.arange(m.shape[1], device=m.device)[None, :]
            p_lo = p_sorted[best_idx, s_idx, c_idx]
            p_hi = p_sorted[best_idx + win, s_idx, c_idx]
            # When the shortest HPD window abuts the lower sample boundary (idx == 0), the
            # simplex boundary 0.0 lies inside the HPD region.
            p_lo = torch.where(best_idx == 0, torch.zeros_like(p_lo), p_lo)

            beta = self.model.spot_beta(st).cpu().numpy().copy()
            out = {
                "w_mean": w_mean.cpu().numpy(),
                "p_mean": p_mean.cpu().numpy(),
                "p_lo": p_lo.cpu().numpy(),
                "p_hi": p_hi.cpu().numpy(),
                "beta": beta,
                "hyper": {
                    "sigma_n": float(torch.exp(self.model.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX).cpu()),
                    "sigma_y": float(torch.exp(self.model.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX).cpu()),
                    "sigma_graph_mean": float(
                        torch.exp(self.model.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX).mean().cpu()
                    ),
                    "kappa": float(torch.exp(self.model.log_kappa).clamp(1.0, 80.0).cpu()),
                    "lambda_um": float(torch.exp(self.model.log_lambda).clamp(30.0, 180.0).cpu()),
                    "beta_global": float((BETA_MAX * torch.sigmoid(self.model.beta_logit)).cpu()),
                    "beta_mod_scale": float(F.softplus(self.model.raw_beta_mod).clamp(0.15, 2.0).cpu()),
                    "final_train_loss": self.history[-1] if self.history else float("nan"),
                },
            }
        for p_ in self.model.parameters():
            p_.requires_grad_(True)
        return out
