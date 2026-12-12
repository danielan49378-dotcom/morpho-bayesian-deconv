"""PyTorch Variational Empirical Bayes deconvolution with open-boundary porous-media Fickian diffusion."""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
import math

import numpy as np
from scipy import optimize, sparse, spatial
import torch
from torch import nn
import torch.nn.functional as F

from morpho_deconv.graphs import directional_tortuosity_barrier, estimate_spot_pitch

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


@contextlib.contextmanager
def _adaptive_cpu_threads(device: torch.device, work_elements: int):
    """Prevents Windows OpenMP thread spin-lock overhead on small/medium tensors while keeping full threads at scale."""
    if device.type != "cpu":
        yield
        return
    prev = torch.get_num_threads()
    target = 1 if work_elements < 120_000 else (min(prev, 2) if work_elements < 600_000 else prev)
    if target != prev:
        torch.set_num_threads(target)
    try:
        yield
    finally:
        if target != prev:
            torch.set_num_threads(prev)


@dataclass
class SlideTensors:
    n_tissue: int
    n_all: int
    pitch: float
    counts_t: torch.Tensor
    counts_all: torch.Tensor
    # Unified directed physical graph: tissue source s in [0, n_tissue) -> destination j in [0, n_all)
    all_src: torch.Tensor
    all_dst: torch.Tensor
    all_dist: torch.Tensor
    all_feat: torch.Tensor
    all_is_tissue_dst: torch.Tensor
    tt_src: torch.Tensor
    tt_dst: torch.Tensor
    tt_edge_idx: torch.Tensor
    has_any_nb: torch.Tensor
    # Biophysical spot fields (porosity, nuclear crowding, boundary score)
    porosity_z: torch.Tensor
    crowding_z: torch.Tensor
    boundary_z: torch.Tensor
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
            "counts_t", "counts_all", "all_src", "all_dst", "all_dist", "all_feat",
            "all_is_tissue_dst", "tt_src", "tt_dst", "tt_edge_idx", "has_any_nb",
            "porosity_z", "crowding_z", "boundary_z", "adj_gated",
            "node_feat", "prior_feat", "log_n", "strata", "log_bg_init", "init_logw",
        ):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                setattr(self, name, val.to(device))
        return self


def _vectorized_neighbor_features(
    slide, he_z: np.ndarray, n_med: float, pitch: float, adj_bleed_sum: np.ndarray
) -> np.ndarray:
    """Vectorized O(|E|) local morphological discontinuity summary (zero Python spot loops)."""
    n = slide.coords.shape[0]
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)
    out = np.zeros((n, 6), dtype=np.float64)
    pairs = spatial.cKDTree(slide.coords).query_pairs(r=1.5 * pitch, output_type="ndarray")
    if pairs.size:
        r_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
        c_idx = np.concatenate([pairs[:, 1], pairs[:, 0]])
        deg = np.maximum(np.bincount(r_idx, minlength=n), 1)
        d_cos = 1.0 - np.sum(morph[r_idx] * morph[c_idx], axis=1)
        out[:, 0] = np.bincount(r_idx, weights=d_cos, minlength=n) / deg
        max_cos = np.zeros(n, dtype=np.float64)
        np.maximum.at(max_cos, r_idx, d_cos)
        out[:, 1] = max_cos
        d_str = np.abs(slide.strata[r_idx] - slide.strata[c_idx]).sum(axis=1)
        out[:, 2] = np.bincount(r_idx, weights=d_str, minlength=n) / deg
        d_n = np.abs(slide.n_tilde[r_idx] - slide.n_tilde[c_idx]) / n_med
        out[:, 3] = np.bincount(r_idx, weights=d_n, minlength=n) / deg
        d_he = np.linalg.norm(he_z[r_idx] - he_z[c_idx], axis=1)
        out[:, 4] = np.bincount(r_idx, weights=d_he, minlength=n) / deg
    out[:, 5] = adj_bleed_sum
    return out


def build_slide_tensors(slide, init_w: np.ndarray, dtype=torch.float32) -> SlideTensors:
    """Packages observable slide & Beer-Lambert stain-physics quantities into O(|E|) sparse PyTorch tensors."""
    s_n, g_n = slide.counts.shape
    pitch = estimate_spot_pitch(slide.coords)
    rad, dist_scale = 2.1 * pitch, 100.0 / pitch

    off_c = slide.off_coords if slide.off_coords is not None else np.zeros((0, 2))
    off_x = slide.off_counts if slide.off_counts is not None else np.zeros((0, g_n))
    coords = np.vstack([slide.coords, off_c])
    counts_all = np.vstack([slide.counts, off_x]).astype(np.float64)

    n_med = max(float(np.median(slide.n_tilde)), 1e-3)
    he_feats = slide.he_feats if slide.he_feats is not None else np.zeros((s_n, 12))
    he_z = (he_feats - he_feats.mean(0, keepdims=True)) / (he_feats.std(0, keepdims=True) + 1e-6)
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)

    por = slide.porosity if slide.porosity is not None else np.full(s_n, 0.50, dtype=np.float64)
    st_mat = slide.structure_tensor if slide.structure_tensor is not None else np.zeros((s_n, 3), dtype=np.float64)
    por_z = (por - por.mean()) / (por.std() + 1e-6)
    crowd_z = (slide.n_tilde - slide.n_tilde.mean()) / (slide.n_tilde.std() + 1e-6)

    if sparse.issparse(slide.adj_bleed):
        adj_bleed_sum = np.asarray(slide.adj_bleed.sum(axis=1)).ravel()
    else:
        adj_bleed_sum = np.asarray(slide.adj_bleed.sum(axis=1)).ravel()

    # Unified open-boundary physical transport graph: tissue spot src -> (tissue U bare-glass) dst
    pairs = spatial.cKDTree(coords).query_pairs(r=rad, output_type="ndarray")
    if pairs.size:
        src_raw = np.concatenate([pairs[:, 0], pairs[:, 1]])
        dst_raw = np.concatenate([pairs[:, 1], pairs[:, 0]])
        keep = src_raw < s_n
        all_src = src_raw[keep].astype(np.int64)
        all_dst = dst_raw[keep].astype(np.int64)
    else:
        all_src = np.zeros(0, dtype=np.int64)
        all_dst = np.zeros(0, dtype=np.int64)

    if all_src.size:
        all_dist = np.linalg.norm(coords[all_src] - coords[all_dst], axis=1) * dist_scale
        is_t_dst = all_dst < s_n
        dst_t_clamped = np.minimum(all_dst, s_n - 1)

        morph_disc = np.where(is_t_dst, 1.0 - np.sum(morph[all_src] * morph[dst_t_clamped], axis=1), 1.0)
        dn_rel = np.where(is_t_dst, np.abs(slide.n_tilde[all_src] - slide.n_tilde[dst_t_clamped]) / n_med, slide.n_tilde[all_src] / n_med)
        d_strata = np.where(is_t_dst, np.abs(slide.strata[all_src] - slide.strata[dst_t_clamped]).sum(axis=1), 1.0)
        # Bare glass has unobstructed aqueous porosity = 1.0
        por_dst = np.where(is_t_dst, por[dst_t_clamped], 1.0)
        d_por = por_dst - por[all_src]
        st_dst = np.where(is_t_dst[:, None], st_mat[dst_t_clamped], st_mat[all_src])
        tau_perp = directional_tortuosity_barrier(coords[all_src], coords[all_dst], st_mat[all_src], st_dst)
        d_he = np.where(is_t_dst, np.linalg.norm(he_z[all_src] - he_z[dst_t_clamped], axis=1), 1.5)

        # Columns: [0] dist/100, [1] d_porosity (sink - src), [2] tau_perp (Eosin barrier), [3] morph_disc,
        #          [4] dn_rel, [5] d_strata, [6] d_he, [7] is_glass_dst
        all_feat = np.stack([
            all_dist / 100.0,
            d_por,
            tau_perp,
            morph_disc,
            dn_rel,
            d_strata,
            d_he,
            (~is_t_dst).astype(np.float64),
        ], axis=1)
        has_any_nb = (np.bincount(all_src, minlength=s_n) > 0).astype(np.float64)
        tt_edge_idx = np.where(is_t_dst)[0].astype(np.int64)
        tt_src, tt_dst = all_src[tt_edge_idx], all_dst[tt_edge_idx]
        glass_deg = np.bincount(all_src[~is_t_dst], minlength=s_n).astype(np.float64)
    else:
        all_dist, all_feat = np.zeros(0), np.zeros((0, 8))
        is_t_dst = np.zeros(0, dtype=bool)
        has_any_nb = np.zeros(s_n, dtype=np.float64)
        tt_edge_idx = tt_src = tt_dst = np.zeros(0, dtype=np.int64)
        glass_deg = np.zeros(s_n, dtype=np.float64)

    nb_feats = _vectorized_neighbor_features(slide, he_z, n_med, pitch, adj_bleed_sum)
    b_raw = adj_bleed_sum + 0.35 * (glass_deg / 6.0)
    bound_z = (b_raw - b_raw.mean()) / (b_raw.std() + 1e-6)

    n_pca_node = min(6, slide.plip_pca.shape[1])
    node_raw = np.hstack([
        nb_feats,
        (slide.n_tilde / n_med)[:, None],
        por[:, None],
        (glass_deg / 6.0)[:, None],
        slide.strata,
        he_z,
        slide.plip_pca[:, :n_pca_node],
    ])
    prior_raw = np.hstack([
        slide.plip_pca,
        slide.adj_gated @ slide.plip_pca,
        he_z,
        slide.strata,
        np.log(np.maximum(slide.n_tilde, 0.5))[:, None],
    ])

    if sparse.issparse(slide.adj_gated):
        coo = slide.adj_gated.tocoo()
        keep_ag = coo.data > 1e-12
        ag_r, ag_c, ag_v = coo.row[keep_ag], coo.col[keep_ag], coo.data[keep_ag]
    else:
        ag_r, ag_c = np.nonzero(slide.adj_gated > 1e-12)
        ag_v = slide.adj_gated[ag_r, ag_c]

    adj_sp = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack([ag_r, ag_c]), dtype=torch.long),
        torch.as_tensor(ag_v, dtype=dtype),
        size=(s_n, s_n), dtype=dtype, check_invariants=False,
    ).coalesce()

    mean_prof = slide.counts.mean(axis=0)
    mean_prof = mean_prof / max(float(mean_prof.sum()), 1e-8)
    bg0 = 0.12 * np.median(slide.counts.sum(axis=1)) / g_n * (0.5 + 0.5 * g_n * mean_prof)

    t = lambda a: torch.as_tensor(a, dtype=dtype)
    return SlideTensors(
        n_tissue=s_n, n_all=coords.shape[0], pitch=pitch,
        counts_t=t(slide.counts.astype(np.float64)), counts_all=t(counts_all),
        all_src=torch.as_tensor(all_src, dtype=torch.long),
        all_dst=torch.as_tensor(all_dst, dtype=torch.long),
        all_dist=t(all_dist), all_feat=t(all_feat),
        all_is_tissue_dst=torch.as_tensor(is_t_dst, dtype=torch.bool),
        tt_src=torch.as_tensor(tt_src, dtype=torch.long),
        tt_dst=torch.as_tensor(tt_dst, dtype=torch.long),
        tt_edge_idx=torch.as_tensor(tt_edge_idx, dtype=torch.long),
        has_any_nb=t(has_any_nb),
        porosity_z=t(por_z), crowding_z=t(crowd_z), boundary_z=t(bound_z),
        adj_gated=adj_sp, adj_bleed_sum=adj_bleed_sum,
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


def precompute_nb_cache(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Precomputes constant lgamma + alpha*log(alpha) terms when NB dispersion alpha is frozen."""
    a = alpha[None, :]
    return torch.lgamma(x + a) - torch.lgamma(a) - torch.lgamma(x + 1.0) + a * torch.log(a)


def nb_log_prob(x: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor, const_cache: torch.Tensor | None = None) -> torch.Tensor:
    a = alpha[None, :]
    log_a_mu = torch.log(a + mu)
    if const_cache is not None:
        return const_cache - a * log_a_mu + x * (torch.log(mu) - log_a_mu)
    return (
        torch.lgamma(x + a) - torch.lgamma(a)
        + a * (torch.log(a) - log_a_mu) + x * (torch.log(mu) - log_a_mu)
    )


class LearnedBleedModel(nn.Module):
    """Variational Empirical Bayes model with unified open-boundary porous-media Fickian diffusion."""

    def __init__(
        self, ref: np.ndarray, stratum_mask: np.ndarray, d_edge: int, d_node: int, d_prior: int,
        mode: str = "learned", dtype=torch.float32,
        ablate_gene_mobility: bool = False,
        ablate_stain_physics: bool = False,
        ablate_open_boundary: bool = False,
    ):
        super().__init__()
        if mode not in ("none", "global", "learned"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.ablate_gene_mobility = ablate_gene_mobility
        self.ablate_stain_physics = ablate_stain_physics
        self.ablate_open_boundary = ablate_open_boundary
        self.gene_eff_prior_sd: float = GENE_EFF_PRIOR_SD
        self.register_buffer("ref", torch.as_tensor(ref, dtype=dtype))
        self.register_buffer("smask", torch.as_tensor(stratum_mask, dtype=dtype))
        n_types, n_genes = ref.shape
        self.register_buffer("gene_eff_prior_mean", torch.zeros(n_genes, dtype=dtype))

        self.prior_mlp = nn.Sequential(nn.Linear(d_prior, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, n_types))
        self.beta_mlp = nn.Sequential(nn.Linear(d_node, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1))
        self.edge_mlp = nn.Sequential(nn.Linear(d_edge, 16), nn.SiLU(), nn.Linear(16, 1))
        with torch.no_grad():
            for layer in (self.beta_mlp[-1], self.edge_mlp[-1]):
                layer.weight.zero_()
                layer.bias.zero_()

        self.log_lambda = nn.Parameter(torch.tensor(math.log(70.0), dtype=dtype))
        self.beta_logit = nn.Parameter(torch.tensor(-1.1, dtype=dtype))
        self.log_glass_affinity = nn.Parameter(torch.tensor(-0.5, dtype=dtype))
        self.raw_beta_mod = nn.Parameter(torch.tensor(0.50, dtype=dtype))
        # First-principles porous-media elasticities (sign-constrained via softplus in forward)
        self.raw_porosity_gain = nn.Parameter(torch.tensor(-1.4, dtype=dtype))
        self.raw_crowding_hindrance = nn.Parameter(torch.tensor(-1.4, dtype=dtype))
        self.raw_boundary_gain = nn.Parameter(torch.tensor(-1.2, dtype=dtype))
        self.raw_edge_porosity = nn.Parameter(torch.tensor(-1.4, dtype=dtype))
        self.raw_edge_tortuosity = nn.Parameter(torch.tensor(-1.4, dtype=dtype))
        # Subcellular transcript-specific mobility d_g (mean-1 normalized, d_g = 1 for none/global or unseen genes)
        self.gene_mob_raw = nn.Parameter(torch.zeros(n_genes, dtype=dtype))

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

    def gene_mobility(self) -> torch.Tensor:
        """Mean-1 transcript-specific lateral diffusivity d_g in [0.40, 1.95] (1.0 in none/global or ablated)."""
        if self.mode != "learned" or self.ablate_gene_mobility:
            return torch.ones_like(self.gene_mob_raw)
        raw = 0.40 + 1.55 * torch.sigmoid(self.gene_mob_raw)
        return raw / raw.mean().clamp_min(1e-6)

    def confusion(self) -> torch.Tensor:
        return torch.softmax(self.confusion_logits, dim=1)

    def _effective_has_nb(self, st: SlideTensors) -> torch.Tensor:
        if not self.ablate_open_boundary:
            return st.has_any_nb
        has_tt = torch.zeros_like(st.has_any_nb)
        if st.tt_src.numel() > 0:
            has_tt.index_fill_(0, st.tt_src, 1.0)
        return has_tt

    def spot_beta(self, st: SlideTensors) -> torch.Tensor:
        if self.mode == "none":
            return torch.zeros(st.n_tissue, dtype=st.counts_t.dtype, device=st.counts_t.device)
        if self.mode == "global":
            return (BETA_MAX * torch.sigmoid(self.beta_logit)).expand(st.n_tissue)
        if self.ablate_stain_physics:
            mod = F.softplus(self.raw_beta_mod).clamp(0.10, 1.8)
            return BETA_MAX * torch.sigmoid(self.beta_logit + mod * torch.tanh(self.beta_mlp(st.node_feat).squeeze(-1)))
        g_por = F.softplus(self.raw_porosity_gain).clamp(0.0, 1.5)
        g_crd = F.softplus(self.raw_crowding_hindrance).clamp(0.0, 1.5)
        g_bnd = F.softplus(self.raw_boundary_gain).clamp(0.0, 1.5)
        phys = g_por * st.porosity_z - g_crd * st.crowding_z + g_bnd * st.boundary_z
        mod = F.softplus(self.raw_beta_mod).clamp(0.10, 1.8)
        return BETA_MAX * torch.sigmoid(self.beta_logit + 0.35 * torch.tanh(phys) + mod * torch.tanh(self.beta_mlp(st.node_feat).squeeze(-1)))

    def unified_edge_kernel(self, st: SlideTensors) -> torch.Tensor:
        """Unified column-stochastic porous-media Fickian kernel over (tissue U bare-glass) neighbors."""
        if st.all_src.numel() == 0:
            return st.all_dist
        lam = torch.exp(self.log_lambda).clamp(30.0, 180.0)
        is_glass = st.all_feat[:, 7]
        glass_aff = self.log_glass_affinity.clamp(-3.0, 1.0)
        logits = -st.all_dist / lam + glass_aff * is_glass
        if self.ablate_open_boundary:
            logits = logits - 1e4 * is_glass
        if self.mode == "learned":
            feat = st.all_feat
            if self.ablate_stain_physics:
                feat = feat.clone()
                feat[:, 1:3] = 0.0
                logits = logits + 2.2 * torch.tanh(self.edge_mlp(feat).squeeze(-1))
            else:
                c_por = F.softplus(self.raw_edge_porosity).clamp(0.0, 2.0)
                c_tau = F.softplus(self.raw_edge_tortuosity).clamp(0.0, 2.0)
                d_por, tau_perp = feat[:, 1], feat[:, 2]
                logits = logits + 0.35 * (c_por * d_por - c_tau * tau_perp) + 2.2 * torch.tanh(self.edge_mlp(feat).squeeze(-1))
        k_all = segment_softmax(logits, st.all_src, st.n_tissue)
        if self.ablate_open_boundary:
            k_all = k_all * (1.0 - is_glass)
        return k_all

    def edge_kernel(self, st: SlideTensors) -> torch.Tensor:
        """Tissue-to-tissue slice of the unified open-boundary transport kernel (sub-stochastic at glass margins)."""
        k_all = self.unified_edge_kernel(st)
        return k_all[st.tt_edge_idx] if st.tt_edge_idx.numel() > 0 else k_all

    def _net_flux_tissue(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        """Computes O(|E|*C) net diffusive cell-abundance flux on tissue spots (incorporating open-boundary glass sink loss)."""
        beta = self.spot_beta(st) * self._effective_has_nb(st)
        k_tt = self.edge_kernel(st)
        inflow = torch.zeros_like(w)
        if st.tt_src.numel() > 0:
            inflow.index_add_(0, st.tt_dst, (beta[st.tt_src] * k_tt)[:, None] * w[st.tt_src])
        return inflow - beta[:, None] * w

    def capture_tissue(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        """Expected cell-equivalent mRNA captured on tissue spots (loses escaped margin flux to bare glass)."""
        if self.mode == "none" or st.all_src.numel() == 0:
            return w
        return (w + self._net_flux_tissue(w, st)).clamp_min(0.0)

    def capture_all(self, w: torch.Tensor, st: SlideTensors) -> torch.Tensor:
        """Unified column-stochastic transport over tissue + bare glass: capture_all(w).sum(0) == w.sum(0)."""
        out = torch.zeros(st.n_all, w.shape[1], dtype=w.dtype, device=w.device)
        if self.mode == "none" or st.all_src.numel() == 0:
            out[: st.n_tissue] = w
            return out
        beta = self.spot_beta(st) * self._effective_has_nb(st)
        k_all = self.unified_edge_kernel(st)
        out[: st.n_tissue] = (1.0 - beta)[:, None] * w
        out.index_add_(0, st.all_dst, (beta[st.all_src] * k_all)[:, None] * w[st.all_src])
        return out

    def expected_gene_counts_tissue(self, w: torch.Tensor, st: SlideTensors, ref_eff: torch.Tensor) -> torch.Tensor:
        """Computes expected somatic+diffused gene capture on tissue in O(|E|*C + S*C*G) with transcript mobility d_g."""
        base = w @ ref_eff
        if self.mode == "none" or st.all_src.numel() == 0:
            return base
        flux = self._net_flux_tissue(w, st)
        d_g = self.gene_mobility()
        return (base + flux @ (ref_eff * d_g[None, :])).clamp_min(1e-8)

    def expected_gene_counts_all(self, w: torch.Tensor, st: SlideTensors, ref_eff: torch.Tensor) -> torch.Tensor:
        """Computes mass-conserving gene capture across tissue + bare glass with transcript mobility d_g."""
        out_w = torch.zeros(st.n_all, w.shape[1], dtype=w.dtype, device=w.device)
        out_w[: st.n_tissue] = w
        base = out_w @ ref_eff
        if self.mode == "none" or st.all_src.numel() == 0:
            return base
        beta = self.spot_beta(st) * self._effective_has_nb(st)
        k_all = self.unified_edge_kernel(st)
        flux = torch.zeros_like(out_w)
        flux[: st.n_tissue] = -beta[:, None] * w
        flux.index_add_(0, st.all_dst, (beta[st.all_src] * k_all)[:, None] * w[st.all_src])
        d_g = self.gene_mobility()
        return (base + flux @ (ref_eff * d_g[None, :])).clamp_min(1e-8)

    def glass_loss_fraction(self, st: SlideTensors) -> torch.Tensor:
        """Fraction of each tissue spot's somatic mRNA that escapes onto bare glass."""
        if self.mode == "none" or self.ablate_open_boundary or st.all_src.numel() == 0 or st.n_all == st.n_tissue:
            return torch.zeros(st.n_tissue, dtype=st.counts_t.dtype, device=st.counts_t.device)
        beta = self.spot_beta(st) * st.has_any_nb
        k_all = self.unified_edge_kernel(st)
        off_m = ~st.all_is_tissue_dst
        loss = torch.zeros(st.n_tissue, dtype=st.counts_t.dtype, device=st.counts_t.device)
        if torch.any(off_m):
            loss.index_add_(0, st.all_src[off_m], beta[st.all_src[off_m]] * k_all[off_m])
        return loss

    def neg_elbo(
        self,
        st: SlideTensors,
        local: dict,
        n_mc: int = 1,
        training: bool = False,
        nb_const_cache: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        m, log_s, v_t, log_bg = local["m"], local["log_s"], local["v"], local["log_bg"]
        ref_eff = self.ref * torch.exp(self.gene_eff())[None, :]
        alpha = torch.exp(self.log_alpha_nb).clamp(0.2, 200.0)
        bg, y_t = torch.exp(log_bg), torch.exp(v_t.clamp(-2.0, 2.0))

        mu_clr = self.prior_mlp(st.prior_feat)
        log_sd_clr = torch.log(torch.exp(self.log_sigma_clr).clamp_min(SIGMA_CLR_FLOOR))
        sd_clr = torch.exp(log_sd_clr)
        log_sd_graph = torch.log(torch.exp(self.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX))
        sd_graph = torch.exp(log_sd_graph)
        log_sd_n = torch.log(torch.exp(self.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX))
        sd_n = torch.exp(log_sd_n)
        kappa = torch.exp(self.log_kappa).clamp(1.0, 80.0)
        log_f, conf = torch.log(st.strata), self.confusion()

        if deterministic:
            # Fast, zero-variance second-order Delta/Laplace variational expectation
            s_vi = torch.exp(log_s).clamp(1e-4, 1.5)
            s_sq = s_vi * s_vi
            u = m.clamp(-8.0, 6.0)
            # Log-normal mean E[exp(u)] = exp(m + 0.5 * s^2)
            w = torch.exp((u + 0.5 * s_sq).clamp(-8.0, 6.0))
            t = w.sum(dim=1).clamp_min(1e-8)
            p = w / t[:, None]
            clr = u - u.mean(dim=1, keepdim=True)

            mu = (y_t[:, None] * (self.expected_gene_counts_tissue(w, st, ref_eff) + bg[None, :])).clamp_min(1e-8)
            ll = nb_log_prob(st.counts_t, mu, alpha, const_cache=nb_const_cache).sum()
            # Second-order diagonal Fisher curvature penalty for variational variance s^2
            info_g = alpha[None, :] / (mu * (alpha[None, :] + mu))
            curv_u = ((y_t[:, None] ** 2) * info_g) @ ((ref_eff * ref_eff).T) * (w * w)
            c_n = w.shape[1]
            curv_prior = (1.0 / (sd_n ** 2)) * (p * p) + ((1.0 - 1.0 / c_n) / (sd_clr[None, :] ** 2))
            ll = ll - 0.5 * ((curv_u.detach() + curv_prior.detach()) * s_sq).sum()

            ll = ll - (0.5 * (((torch.log(t) - st.log_n) / sd_n) ** 2) + log_sd_n).sum()
            clr_eval = clr.detach() if training else clr
            ll = ll - (0.5 * (((clr_eval - mu_clr) / sd_clr[None, :]) ** 2) + log_sd_clr[None, :]).sum()

            kq = kappa * (p @ self.smask.T @ conf).clamp_min(1e-4)
            ll = ll + (torch.lgamma(kappa) - torch.lgamma(kq).sum(1) + ((kq - 1.0) * log_f).sum(1)).sum()

            diff_clr = clr - torch.sparse.mm(st.adj_gated, clr)
            diff_eval = diff_clr.detach() if training else diff_clr
            ll = ll - (0.5 * ((diff_eval / sd_graph[None, :]) ** 2) + log_sd_graph[None, :]).sum()
            exp_ll = ll
        else:
            exp_ll = 0.0
            s_vi = torch.exp(log_s)
            for _ in range(n_mc):
                u = (m + s_vi * torch.randn_like(m)).clamp(-8.0, 6.0)
                w = torch.exp(u)
                t = w.sum(dim=1)
                p = w / t[:, None]
                clr = u - u.mean(dim=1, keepdim=True)

                mu = (y_t[:, None] * (self.expected_gene_counts_tissue(w, st, ref_eff) + bg[None, :])).clamp_min(1e-8)
                ll = nb_log_prob(st.counts_t, mu, alpha, const_cache=nb_const_cache).sum()
                ll = ll - (0.5 * (((torch.log(t) - st.log_n) / sd_n) ** 2) + log_sd_n).sum()
                clr_eval = clr.detach() if training else clr
                ll = ll - (0.5 * (((clr_eval - mu_clr) / sd_clr[None, :]) ** 2) + log_sd_clr[None, :]).sum()

                kq = kappa * (p @ self.smask.T @ conf).clamp_min(1e-4)
                ll = ll + (torch.lgamma(kappa) - torch.lgamma(kq).sum(1) + ((kq - 1.0) * log_f).sum(1)).sum()

                diff_clr = clr - torch.sparse.mm(st.adj_gated, clr)
                diff_eval = diff_clr.detach() if training else diff_clr
                ll = ll - (0.5 * ((diff_eval / sd_graph[None, :]) ** 2) + log_sd_graph[None, :]).sum()
                exp_ll = exp_ll + ll / n_mc

        log_sd_y = torch.log(torch.exp(self.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX))
        sd_y = torch.exp(log_sd_y)
        v_eval = v_t.detach() if training else v_t
        lp = -(0.5 * ((v_eval / sd_y) ** 2) + log_sd_y).sum()
        lp = lp - 0.5 * (((self.gene_eff() - self.gene_eff_prior_mean) / self.gene_eff_prior_sd) ** 2).sum()
        return -(exp_ll + lp + log_s.sum())

    @torch.no_grad()
    def laplace_covariance(self, st: SlideTensors, local: dict) -> torch.Tensor:
        """Exact float64 (C+1)x(C+1) Müller (2013) HC1 Bayesian sandwich covariance with open-boundary transport coupling."""
        m = local["m"].clamp(-8.0, 6.0)
        w = torch.exp(m)
        p = w / w.sum(dim=1, keepdim=True)
        s_n, c_n = w.shape
        device, dtype = w.device, w.dtype

        ref_eff = self.ref * torch.exp(self.gene_eff())[None, :]
        d_g = self.gene_mobility()
        alpha = torch.exp(self.log_alpha_nb).clamp(0.2, 200.0)
        bg, y_t = torch.exp(local["log_bg"]), torch.exp(local["v"].clamp(-2.0, 2.0))
        sd_y = torch.exp(self.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX)

        mu = (y_t[:, None] * (self.expected_gene_counts_tissue(w, st, ref_eff) + bg[None, :])).clamp_min(1e-8)
        info_mu = alpha[None, :] / (mu * (alpha[None, :] + mu))
        hc1 = float(st.counts_t.shape[1]) / float(max(st.counts_t.shape[1] - (c_n + 1), 1))
        score_mu = (st.counts_t / mu) - ((st.counts_t + alpha[None, :]) / (mu + alpha[None, :]))
        meat_mu = torch.maximum(hc1 * (score_mu * score_mu), info_mu)

        if self.mode == "none" or st.all_src.numel() == 0:
            diag_m = torch.ones((s_n, 1), dtype=dtype, device=device)
            a_bread, a_meat = (y_t[:, None] ** 2) * info_mu, (y_t[:, None] ** 2) * meat_mu
        else:
            beta = self.spot_beta(st) * st.has_any_nb
            k_tt = self.edge_kernel(st)
            diag_m = (1.0 - beta[:, None] * d_g[None, :]).clamp_min(0.05)
            diag_w = (y_t[:, None] * diag_m) ** 2
            a_bread = diag_w * info_mu
            a_meat = diag_w * meat_mu
            if st.tt_src.numel() > 0:
                edge_w = ((y_t[st.tt_dst] * beta[st.tt_src] * k_tt)[:, None] * d_g[None, :]) ** 2
                a_bread.index_add_(0, st.tt_src, edge_w * info_mu[st.tt_dst])
                a_meat.index_add_(0, st.tt_src, edge_w * meat_mu[st.tt_dst])

        h_nb = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        j_nb = torch.zeros((s_n, c_n + 1, c_n + 1), dtype=dtype, device=device)
        ref_t = ref_eff.T
        for s0 in range(0, s_n, 128):
            s1 = min(s0 + 128, s_n)
            wb = w[s0:s1]
            ww = wb[:, :, None] * wb[:, None, :]
            h_nb[s0:s1, :c_n, :c_n] = torch.matmul(ref_eff[None] * a_bread[s0:s1, None, :], ref_t) * ww
            j_nb[s0:s1, :c_n, :c_n] = torch.matmul(ref_eff[None] * a_meat[s0:s1, None, :], ref_t) * ww
            dm_slice = diag_m[s0:s1] if diag_m.shape[1] > 1 else diag_m[s0:s1]
            scale_uv = y_t[s0:s1, None] * dm_slice * mu[s0:s1]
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

        # Spatial graph precision contribution on diagonal blocks
        sd_graph = torch.exp(self.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX)
        h_prior[:, :c_n, :c_n] += 0.35 * (p_clr.T @ (torch.diag(1.0 / (sd_graph ** 2)) @ p_clr))[None]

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

        # First-order Neumann spatial cross-spot covariance inflation from inverting M(beta, K)
        if self.mode != "none" and st.tt_src.numel() > 0:
            beta = (self.spot_beta(st) * st.has_any_nb).to(torch.float64)
            k_tt = self.edge_kernel(st).to(torch.float64)
            w_edge_sq = ((beta[st.tt_src] * k_tt) / (1.0 - beta[st.tt_dst]).clamp_min(0.25)) ** 2
            nb_cov = torch.zeros_like(cov)
            nb_cov.index_add_(0, st.tt_dst, w_edge_sq[:, None, None] * cov[st.tt_src])
            cov = cov + 0.50 * nb_cov

        return (0.5 * (cov + cov.transpose(1, 2))).to(dtype)


def _init_local(st: SlideTensors, init_m: torch.Tensor | None = None) -> dict:
    m0 = init_m.clone() if init_m is not None else st.init_logw.clone()
    return {
        "m": m0.requires_grad_(True),
        "log_s": torch.full_like(st.init_logw, math.log(0.10)).requires_grad_(True),
        "v": torch.zeros(st.n_tissue, dtype=st.init_logw.dtype, device=st.init_logw.device, requires_grad=True),
        "log_bg": st.log_bg_init.clone().requires_grad_(True),
    }


def _step_lr(opt: torch.optim.Optimizer, bases: list[float], it: int, n_iters: int) -> None:
    scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters, 1)))
    for g, b in zip(opt.param_groups, bases):
        g["lr"] = b * scale


class LearnedDeconvolver:
    """Two-stage Variational Empirical Bayes trainer and fast deterministic sandwich-HPD inferencer."""

    def __init__(
        self, ref_scaled: np.ndarray, stratum_mask: np.ndarray, mode: str = "learned",
        train_iters: int = 800, test_iters: int = 550, seed: int = 0, device: str = "auto",
        ablate_gene_mobility: bool = False,
        ablate_stain_physics: bool = False,
        ablate_open_boundary: bool = False,
    ):
        self.ref, self.smask, self.mode = ref_scaled, stratum_mask, mode
        self.train_iters, self.test_iters, self.seed = train_iters, test_iters, seed
        self.ablate_gene_mobility = ablate_gene_mobility
        self.ablate_stain_physics = ablate_stain_physics
        self.ablate_open_boundary = ablate_open_boundary
        self.device = select_device(device)
        self.model: LearnedBleedModel | None = None
        self.node_stats: tuple[np.ndarray, np.ndarray] | None = None
        self.prior_stats: tuple[np.ndarray, np.ndarray] | None = None
        self._final_loss: float = float("nan")
        self._stage1_locals: list[dict] | None = None
        self._plat_spread: float = 0.0
        self._strata_l1: float = 0.0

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
            self.ref, self.smask, train[0].all_feat.shape[1], node_all.shape[1], prior_all.shape[1],
            mode="none", dtype=train[0].counts_t.dtype,
            ablate_gene_mobility=self.ablate_gene_mobility,
            ablate_stain_physics=self.ablate_stain_physics,
            ablate_open_boundary=self.ablate_open_boundary,
        ).to(self.device)

        # Gate A: Strictly observable training-bulk cross-platform shift detector
        x_bulk = np.maximum(sum(st.counts_t.detach().cpu().numpy().sum(axis=0) for st in train), 1e-6)
        r_bulk = np.maximum(self.ref.mean(axis=0), 1e-8)
        scale_b = float(x_bulk.sum() / max(float(r_bulk.sum()), 1e-8))
        raw_g = np.log((x_bulk + 1.0) / (scale_b * r_bulk + 1.0))
        raw_g -= float(np.median(raw_g))
        s_plat = float(1.4826 * np.median(np.abs(raw_g)))
        self._plat_spread = s_plat
        if s_plat >= 0.85:
            with torch.no_grad():
                g_init = torch.as_tensor(np.clip(0.72 * raw_g, -2.5, 2.5), dtype=train[0].counts_t.dtype, device=self.device)
                g_init = g_init - g_init.mean()
                self.model.gene_eff_raw.copy_(g_init)
                self.model.gene_eff_prior_mean.copy_(g_init)
            self.model.gene_eff_prior_sd = 0.65

        # Gate B: Strictly observable pan-organ H&E cytometry confusion auto-calibration via unconstrained RNA ridge
        r_adj_np = np.asarray(self.ref, dtype=np.float64) * np.exp(
            self.model.gene_eff().detach().cpu().numpy()[None, :]
        )
        pinv_r = np.linalg.solve(r_adj_np @ r_adj_np.T + 1.5 * np.eye(r_adj_np.shape[0]), r_adj_np).T
        sm_t = np.asarray(self.smask, dtype=np.float64).T
        p_rna_all = np.vstack([
            (
                np.maximum(st.counts_t.detach().cpu().numpy() @ pinv_r, 1e-4)
                / np.maximum(np.maximum(st.counts_t.detach().cpu().numpy() @ pinv_r, 1e-4).sum(axis=1, keepdims=True), 1e-8)
            ) @ sm_t
            for st in train
        ])
        f_obs_all = np.vstack([st.strata.detach().cpu().numpy() for st in train])
        strata_l1 = float(np.abs(p_rna_all.mean(axis=0) - f_obs_all.mean(axis=0)).sum())
        self._strata_l1 = strata_l1

        locals_ = [_init_local(st) for st in train]
        prior_params = list(self.model.prior_mlp.parameters())
        transport_params = (
            list(self.model.beta_mlp.parameters()) + list(self.model.edge_mlp.parameters())
            + [
                self.model.log_lambda, self.model.beta_logit, self.model.log_glass_affinity, self.model.raw_beta_mod,
                self.model.raw_porosity_gain, self.model.raw_crowding_hindrance, self.model.raw_boundary_gain,
                self.model.raw_edge_porosity, self.model.raw_edge_tortuosity, self.model.gene_mob_raw,
            ]
        )
        fast_params = []
        if strata_l1 >= 0.30:
            c_cols = [optimize.nnls(p_rna_all, f_obs_all[:, k])[0] for k in range(f_obs_all.shape[1])]
            c_hat = np.clip(np.column_stack(c_cols), 0.04, None)
            c_hat /= c_hat.sum(axis=1, keepdims=True)
            with torch.no_grad():
                self.model.confusion_logits.copy_(torch.log(torch.as_tensor(c_hat, dtype=train[0].counts_t.dtype, device=self.device)))
            fast_params = [self.model.confusion_logits, self.model.log_kappa]

        skip_ids = {id(p) for p in prior_params + transport_params + fast_params}
        param_groups = [
            {"params": [p for p in self.model.parameters() if id(p) not in skip_ids], "lr": 1.0e-2},
            {"params": prior_params, "lr": 1.0e-2, "weight_decay": 1e-3},
            {"params": [p for loc in locals_ for p in loc.values()], "lr": 5.0e-2},
        ]
        bases = [1.0e-2, 1.0e-2, 5.0e-2]
        if fast_params:
            param_groups.append({"params": fast_params, "lr": 3.0e-2})
            bases.append(3.0e-2)
        opt = torch.optim.Adam(param_groups)
        norm = sum(st.n_tissue * st.counts_t.shape[1] for st in train)

        self.model.train(True)
        with _adaptive_cpu_threads(self.device, norm):
            for it in range(self.train_iters):
                _step_lr(opt, bases, it, self.train_iters)
                opt.zero_grad()
                loss = sum(self.model.neg_elbo(st, loc, n_mc=1, training=True, deterministic=False) for st, loc in zip(train, locals_)) / norm
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                opt.step()

        self._final_loss = float(loss.detach().cpu())
        self._stage1_locals = locals_
        return self

    def clone_for_mode(
        self,
        mode: str,
        ablate_gene_mobility: bool | None = None,
        ablate_stain_physics: bool | None = None,
        ablate_open_boundary: bool | None = None,
    ) -> "LearnedDeconvolver":
        agm = self.ablate_gene_mobility if ablate_gene_mobility is None else ablate_gene_mobility
        asp = self.ablate_stain_physics if ablate_stain_physics is None else ablate_stain_physics
        aob = self.ablate_open_boundary if ablate_open_boundary is None else ablate_open_boundary
        out = LearnedDeconvolver(
            self.ref, self.smask, mode, self.train_iters, self.test_iters, self.seed, str(self.device),
            ablate_gene_mobility=agm, ablate_stain_physics=asp, ablate_open_boundary=aob,
        )
        out.node_stats, out.prior_stats, out._final_loss = self.node_stats, self.prior_stats, self._final_loss
        out._plat_spread, out._strata_l1 = self._plat_spread, self._strata_l1
        out.model = copy.deepcopy(self.model)
        assert out.model is not None
        out.model.mode = mode
        out.model.ablate_gene_mobility = agm
        out.model.ablate_stain_physics = asp
        out.model.ablate_open_boundary = aob
        out.model.gene_eff_prior_sd = self.model.gene_eff_prior_sd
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

        w_somas, ys, log_bgs, nb_caches_all = [], [], [], []
        with torch.no_grad():
            for st, loc in zip(train, self._stage1_locals):
                w_post = torch.exp(loc["m"].clamp(-8.0, 6.0))
                p_mix = 0.65 * (w_post / w_post.sum(1, keepdim=True)) + 0.35 * torch.softmax(self.model.prior_mlp(st.prior_feat), dim=1)
                p_concord = torch.sparse.mm(st.adj_gated, torch.sparse.mm(st.adj_gated, p_mix))
                w_somas.append(((p_concord / p_concord.sum(1, keepdim=True)) * torch.exp(st.log_n)[:, None]).detach())

                y_t = torch.exp(loc["v"].clamp(-2.0, 2.0)).detach()
                ys.append(torch.cat([y_t, torch.ones(st.n_all - st.n_tissue, dtype=y_t.dtype, device=y_t.device)]) if st.n_all > st.n_tissue else y_t)
                bg_init = torch.log(0.55 * st.counts_all[st.n_tissue:].mean(0).clamp_min(1e-4)) if st.n_all > st.n_tissue else loc["log_bg"].detach().clone()
                log_bgs.append(bg_init.clone().requires_grad_(True))
                nb_caches_all.append(precompute_nb_cache(st.counts_all, alpha))

        norm = sum(st.n_all * st.counts_t.shape[1] for st in train)

        with _adaptive_cpu_threads(self.device, norm):
            # Step 2a: global (log_lambda, beta_logit, log_glass_affinity) + ambient log_bg on unified tissue + glass NB likelihood
            self.model.mode = "global"
            opt_g = torch.optim.Adam([
                {"params": [self.model.log_lambda, self.model.beta_logit, self.model.log_glass_affinity], "lr": 3.0e-2},
                {"params": log_bgs, "lr": 3.0e-2},
            ])
            n_2a = min(150, max(40, self.train_iters // 3))
            for it in range(n_2a):
                _step_lr(opt_g, [3.0e-2, 3.0e-2], it, n_2a)
                opt_g.zero_grad()
                loss = sum(
                    -nb_log_prob(
                        st.counts_all,
                        (y[:, None] * (self.model.expected_gene_counts_all(w_s, st, ref_eff) + torch.exp(lbg)[None])).clamp_min(1e-8),
                        alpha,
                        const_cache=c_all,
                    ).sum() / norm
                    for st, w_s, y, lbg, c_all in zip(train, w_somas, ys, log_bgs, nb_caches_all)
                ) + 0.02 * ((self.model.log_lambda - math.log(70.0)) ** 2)
                loss.backward()
                opt_g.step()

            if self.mode == "global":
                self._final_loss = float(loss.detach().cpu())
                return self

            # Step 2b: porous-media Fickian elasticities + histology modulation + transcript mobility d_g
            self.model.mode = "learned"
            self.model.train(True)
            b0 = float((BETA_MAX * torch.sigmoid(self.model.beta_logit)).detach().cpu())
            net_params = list(self.model.beta_mlp.parameters()) + list(self.model.edge_mlp.parameters())
            phys_params = [
                self.model.log_lambda, self.model.beta_logit, self.model.log_glass_affinity, self.model.raw_beta_mod,
                self.model.raw_porosity_gain, self.model.raw_crowding_hindrance, self.model.raw_boundary_gain,
                self.model.raw_edge_porosity, self.model.raw_edge_tortuosity,
            ]
            opt_l = torch.optim.AdamW([
                {"params": net_params, "lr": 1.2e-2, "weight_decay": 2.0e-2},
                {"params": phys_params, "lr": 5.0e-3, "weight_decay": 0.0},
                {"params": [self.model.gene_mob_raw], "lr": 1.0e-2, "weight_decay": 0.0},
                {"params": log_bgs, "lr": 8.0e-3, "weight_decay": 0.0},
            ])
            n_2b = min(220, max(50, int(round(0.50 * self.train_iters))))
            for it in range(n_2b):
                _step_lr(opt_l, [1.2e-2, 5.0e-3, 1.0e-2, 8.0e-3], it, n_2b)
                opt_l.zero_grad()
                loss = 0.0
                for st, w_s, y, lbg, c_all in zip(train, w_somas, ys, log_bgs, nb_caches_all):
                    mu = (y[:, None] * (self.model.expected_gene_counts_all(w_s, st, ref_eff) + torch.exp(lbg)[None])).clamp_min(1e-8)
                    nll = -nb_log_prob(st.counts_all, mu, alpha, const_cache=c_all).sum()
                    beta_s = self.model.spot_beta(st)
                    raw_z = self.model.beta_mlp(st.node_feat).squeeze(-1)
                    quiet = torch.as_tensor(st.adj_bleed_sum < 0.05, dtype=beta_s.dtype, device=beta_s.device)
                    reg_b = 0.15 * st.counts_t.shape[1] * (quiet * (beta_s - 0.50 * b0).clamp_min(0.0) ** 2).sum()
                    reg_pre = 0.008 * st.counts_t.shape[1] * (raw_z ** 2).sum()
                    loss = loss + (nll + reg_b + reg_pre) / norm
                # Empirical Bayes shrinkage on transcript mobility log-deviation around 1.0
                reg_mob = 0.08 * ((self.model.gene_mob_raw) ** 2).mean()
                loss = loss + 0.02 * ((self.model.log_lambda - math.log(70.0)) ** 2) + reg_mob
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_params + phys_params, 5.0)
                opt_l.step()

            # Step 2c: post-unmixing recalibration of (log_sigma_n, log_sigma_y)
            norm_t = sum(st.n_tissue * st.counts_t.shape[1] for st in train)
            nb_caches_t = [precompute_nb_cache(st.counts_t, alpha) for st in train]
            ref_locals = [{k: v.detach().clone().requires_grad_(True) for k, v in loc.items()} for loc in self._stage1_locals]
            opt_c = torch.optim.Adam([
                {"params": [self.model.log_sigma_n, self.model.log_sigma_y], "lr": 1.5e-2},
                {"params": [loc["m"] for loc in ref_locals] + [loc["v"] for loc in ref_locals], "lr": 2.5e-2},
            ])
            n_2c = min(60, max(15, self.train_iters // 10))
            for it in range(n_2c):
                _step_lr(opt_c, [1.5e-2, 2.5e-2], it, n_2c)
                opt_c.zero_grad()
                (
                    sum(
                        self.model.neg_elbo(st, loc, n_mc=1, training=True, nb_const_cache=c_t, deterministic=False)
                        for st, loc, c_t in zip(train, ref_locals, nb_caches_t)
                    ) / norm_t
                ).backward()
                opt_c.step()

        self._final_loss = float(loss.detach().cpu())
        return self

    def fit(self, train: list[SlideTensors]) -> "LearnedDeconvolver":
        return self.fit_stage1(train).fit_stage2_kernel(train)

    def infer(self, st: SlideTensors, n_post: int = 400, ci: float = 0.90, presence_thresh: float = 0.02) -> dict:
        assert self.model is not None
        torch.manual_seed(self.seed + 7)
        st.to(self.device)
        self._standardize(st)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            alpha = torch.exp(self.model.log_alpha_nb).clamp(0.2, 200.0)
            nb_cache_t = precompute_nb_cache(st.counts_t, alpha)

        loc = _init_local(st)
        opt = torch.optim.Adam(list(loc.values()), lr=5.5e-2)
        norm = st.n_tissue * st.counts_t.shape[1]
        eff_test_iters = self.test_iters if self.test_iters <= 120 else max(180, int(round(0.62 * self.test_iters)))
        mc_switch = int(0.75 * eff_test_iters)

        with _adaptive_cpu_threads(self.device, norm):
            for it in range(eff_test_iters):
                _step_lr(opt, [5.5e-2], it, eff_test_iters)
                opt.zero_grad()
                n_mc = 1 if it < mc_switch else 2
                (self.model.neg_elbo(st, loc, n_mc=n_mc, training=False, nb_const_cache=nb_cache_t, deterministic=False) / norm).backward()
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
            p_samp = w_samp / w_samp.sum(2, keepdim=True)
            p_sd = p_samp.std(dim=0)
            # Bayesian Local False Sign / Presence Rate (Stephens 2017): P(p_{s,c} <= presence_thresh | Y)
            lfsr = (p_samp <= presence_thresh).to(m.dtype).mean(dim=0)

            p_sorted, _ = torch.sort(p_samp, dim=0)
            win = max(1, int(math.ceil(ci * n_post)))
            best_idx = torch.argmin(p_sorted[win:] - p_sorted[: n_post - win], dim=0)
            s_idx = torch.arange(st.n_tissue, device=m.device)[:, None]
            c_idx = torch.arange(m.shape[1], device=m.device)[None, :]
            p_lo = torch.where(best_idx == 0, torch.zeros_like(p_mean), p_sorted[best_idx, s_idx, c_idx])
            p_hi = p_sorted[best_idx + win, s_idx, c_idx]

            out = {
                "w_mean": w_mean.cpu().numpy(),
                "p_mean": p_mean.cpu().numpy(),
                "p_sd": p_sd.cpu().numpy(),
                "p_lo": p_lo.cpu().numpy(),
                "p_hi": p_hi.cpu().numpy(),
                "lfsr": lfsr.cpu().numpy(),
                "beta": self.model.spot_beta(st).cpu().numpy().copy(),
                "glass_loss_frac": self.model.glass_loss_fraction(st).cpu().numpy().copy(),
                "gene_mobility": self.model.gene_mobility().cpu().numpy().copy(),
                "y_tech": torch.exp(loc["v"].clamp(-2.0, 2.0)).cpu().numpy().copy(),
                "bg_gene": torch.exp(loc["log_bg"]).cpu().numpy().copy(),
                "hyper": {
                    "sigma_n": float(torch.exp(self.model.log_sigma_n).clamp(SIGMA_N_FLOOR, SIGMA_N_MAX).cpu()),
                    "sigma_y": float(torch.exp(self.model.log_sigma_y).clamp(SIGMA_Y_FLOOR, SIGMA_Y_MAX).cpu()),
                    "sigma_graph_mean": float(torch.exp(self.model.log_sigma_graph).clamp(SIGMA_GRAPH_FLOOR, SIGMA_GRAPH_MAX).mean().cpu()),
                    "kappa": float(torch.exp(self.model.log_kappa).clamp(1.0, 80.0).cpu()),
                    "lambda_um": float(torch.exp(self.model.log_lambda).clamp(30.0, 180.0).cpu()),
                    "beta_global": float((BETA_MAX * torch.sigmoid(self.model.beta_logit)).cpu()),
                    "beta_mod_scale": float(F.softplus(self.model.raw_beta_mod).clamp(0.10, 1.8).cpu()),
                    "porosity_gain": float(F.softplus(self.model.raw_porosity_gain).clamp(0.0, 1.5).cpu()),
                    "tortuosity_impedance": float(F.softplus(self.model.raw_edge_tortuosity).clamp(0.0, 2.5).cpu()),
                    "final_train_loss": self._final_loss,
                },
            }
        for p_ in self.model.parameters():
            p_.requires_grad_(True)
        return out
