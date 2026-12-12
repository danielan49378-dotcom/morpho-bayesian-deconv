"""Classical NB MAP ablations (M0–M5, M4_Oracle_Mixing) and external baselines (NNLS, SpotClean-2Step)."""

from __future__ import annotations

import copy
import math
import numpy as np
from scipy import optimize, sparse, spatial
from scipy.sparse import linalg as sp_linalg

from morpho_deconv.graphs import estimate_spot_pitch, heuristic_mix_op
from morpho_deconv.types import STRATUM_MASK, SpatialSlide


class MorphoBayesianDeconvolver:
    """Negative binomial MAP deconvolution engine with empirical Bayes prior calibration."""

    def __init__(self, ref_g: np.ndarray, stratum_mask: np.ndarray | None = None, nb_alpha: float = 10.0, n_hat: float = 8.0):
        self.ref_g = np.asarray(ref_g, dtype=np.float64)
        self.n_types, self.n_genes = self.ref_g.shape
        self.stratum_mask = np.asarray(stratum_mask, dtype=np.float64) if stratum_mask is not None else STRATUM_MASK
        if self.stratum_mask.shape[1] != self.n_types:
            raise ValueError(f"stratum_mask has {self.stratum_mask.shape[1]} types, expected {self.n_types}")
        self.nb_alpha, self.n_hat, self.tau, self.umi_scale = nb_alpha, n_hat, 2.5, 1.0
        self.pinv: np.ndarray | None = None
        self.ridge_w: np.ndarray | None = None
        self.ridge_b: np.ndarray | None = None
        self.train_anchor_w: list[np.ndarray] = []

    def fit_training_priors(self, train_slides: list[SpatialSlide]) -> None:
        n_all = np.concatenate([s.n_tilde for s in train_slides])
        disp = max(float(np.var(n_all, ddof=1)) / max(float(np.mean(n_all)), 1e-6), 0.25)
        self.tau = float(np.clip(1.2 / disp, 1.8, 6.0))

        umis = np.concatenate([s.counts.sum(axis=1) for s in train_slides])
        self.umi_scale = float(np.median(umis) / max(float(np.mean(n_all)) * float(np.mean(self.ref_g.sum(axis=1))), 1e-6))

        g_sc = self.ref_g * self.umi_scale
        self.pinv = np.linalg.solve(g_sc @ g_sc.T + 1.5 * np.eye(self.n_types), g_sc).T

        x_list, y_list, self.train_anchor_w = [], [], []
        for s in train_slides:
            w_a, p_a = self.solve_slide(s, s.n_tilde, tau_w=self.tau, f_strata=s.strata, n_iters=90)
            self.train_anchor_w.append(w_a)
            lp = np.log(np.clip(p_a, 1e-4, 1.0))
            x_list.append(s.plip_pca)
            y_list.append(lp - lp.mean(axis=1, keepdims=True))

        x_tr, y_tr = np.vstack(x_list), np.vstack(y_list)
        self.ridge_w = np.linalg.solve(x_tr.T @ x_tr + 0.35 * x_tr.shape[0] * np.eye(x_tr.shape[1]), x_tr.T @ y_tr)
        self.ridge_b = y_tr.mean(axis=0, keepdims=True)

    def _prior_targets(self, slide: SpatialSlide, use_strata: bool, use_plip: bool, rng: np.random.Generator | None = None):
        n_t, strata, pca = slide.n_tilde.copy(), slide.strata.copy(), slide.plip_pca.copy()
        if rng is not None:
            idx = rng.permutation(n_t.shape[0])
            n_t, strata, pca = n_t[idx], strata[idx], pca[idx]
        p_plip = None
        if use_plip and self.ridge_w is not None:
            logits = pca @ self.ridge_w + self.ridge_b
            exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
            p_plip = exp_l / exp_l.sum(axis=1, keepdims=True)
        return n_t, (strata if use_strata else None), p_plip

    def solve_slide(
        self, slide: SpatialSlide, n_target: np.ndarray, tau_w: float, f_strata: np.ndarray | None = None,
        p_plip: np.ndarray | None = None, adj: np.ndarray | None = None, graph_w: float = 0.0,
        mix_op: np.ndarray | None = None, n_iters: int = 115,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = slide.counts.astype(np.float64)
        s_spots, g_genes = x.shape
        g_ref, alpha, n_col, smask = self.ref_g * self.umi_scale, self.nb_alpha, n_target[:, None], self.stratum_mask

        mean_prof = x.mean(axis=0, keepdims=True)
        mean_prof /= max(float(mean_prof.sum()), 1e-8)
        s_bg = 0.12 * np.median(x.sum(axis=1)) / g_genes * (0.5 + 0.5 * g_genes * mean_prof)

        if self.pinv is not None:
            w0 = np.maximum((x - s_bg) @ self.pinv, 1e-2)
            w0 = w0 / (w0.sum(axis=1, keepdims=True) + 1e-8) * n_col
        else:
            w0 = np.repeat(n_col / self.n_types, self.n_types, axis=1)

        u, v = np.log(np.clip(w0, 1e-3, 200.0)), np.zeros((s_spots, 1))
        mu_u, vu_u = np.zeros_like(u), np.zeros_like(u)
        mu_v, vu_v = np.zeros_like(v), np.zeros_like(v)
        w_sc, v_sc, s_sc, p_sc, g_sc = 0.10 * g_genes * tau_w, 0.25 * g_genes, 0.14 * g_genes * min(tau_w, 2.5), 0.16 * g_genes, 0.14 * g_genes * graph_w

        for it in range(1, n_iters + 1):
            w = np.exp(np.clip(u, -8.0, 6.0))
            y = np.exp(np.clip(v, -1.5, 1.5))
            w_tot = w.sum(axis=1, keepdims=True) + 1e-12
            p = w / w_tot
            w_eff = mix_op @ w if mix_op is not None else w

            m = np.maximum(y * (w_eff @ g_ref + s_bg), 1e-8)
            dm = (x + alpha) / (m + alpha) - (x / m)
            grad_ll = y * (dm @ g_ref.T)
            if mix_op is not None:
                grad_ll = mix_op.T @ grad_ll

            grad_w = grad_ll + w_sc * 2.0 * (w_tot - n_col) / np.maximum(n_col, 0.5)
            grad_v = np.sum(dm * m, axis=1, keepdims=True) + 2.0 * v_sc * v
            if f_strata is not None:
                grad_w += s_sc * ((1.0 / w_tot) - (f_strata / (w @ smask.T + 1e-8))) @ smask
            if p_plip is not None:
                dp = p - p_plip
                grad_w += (p_sc / w_tot) * (dp - np.sum(p * dp, axis=1, keepdims=True))
            if adj is not None and graph_w > 0.0:
                dp_g = p - adj @ p
                grad_w += (g_sc / w_tot) * (dp_g - np.sum(p * dp_g, axis=1, keepdims=True))

            gu = grad_w * w
            lr = 0.085 * (0.15 + 0.425 * (1.0 + math.cos(math.pi * it / n_iters)))
            mu_u, vu_u = 0.88 * mu_u + 0.12 * gu, 0.995 * vu_u + 0.005 * (gu ** 2)
            mu_v, vu_v = 0.88 * mu_v + 0.12 * grad_v, 0.995 * vu_v + 0.005 * (grad_v ** 2)
            step = lr * math.sqrt(1.0 - 0.995 ** it) / (1.0 - 0.88 ** it)
            u -= step * mu_u / (np.sqrt(vu_u) + 1e-8)
            v -= step * mu_v / (np.sqrt(vu_v) + 1e-8)

        w_est = np.exp(np.clip(u, -8.0, 6.0))
        if adj is not None and graph_w > 0.0:
            w_est = (1.0 - 0.5 * graph_w) * w_est + (0.5 * graph_w) * (adj @ w_est)
            if tau_w > 1.0:
                p_sm = w_est / np.maximum(w_est.sum(axis=1, keepdims=True), 1e-12)
                w_est = p_sm * (0.80 * w_est.sum(axis=1) + 0.20 * n_target)[:, None]
        return w_est, w_est / np.maximum(w_est.sum(axis=1, keepdims=True), 1e-12)

    def solve_nnls(self, slide: SpatialSlide) -> tuple[np.ndarray, np.ndarray]:
        x, a_mat = slide.counts.astype(np.float64), (self.ref_g * self.umi_scale).T
        w_est = np.array([np.maximum(optimize.nnls(a_mat, x[s])[0], 1e-6) for s in range(x.shape[0])], dtype=np.float64)
        return w_est, w_est / np.maximum(w_est.sum(axis=1, keepdims=True), 1e-12)

    def solve_spotclean_twostep(self, slide: SpatialSlide) -> tuple[np.ndarray, np.ndarray]:
        """Two-step global decontamination from glass spots -> M0 NB solve (no histology/truth)."""
        x = slide.counts.astype(np.float64)
        s_n = x.shape[0]
        pitch = estimate_spot_pitch(slide.coords)

        if slide.off_counts is not None and slide.off_counts.shape[0] >= 5:
            off_tot = slide.off_counts.sum(axis=1)
            q25 = np.percentile(off_tot, 25)
            far = off_tot <= max(q25, 1.0)
            amb = slide.off_counts[far].mean(axis=0) if np.any(far) else slide.off_counts.mean(axis=0)
            excess = max(float(np.percentile(off_tot, 85) - q25), 0.0)
            beta_glob = float(np.clip(excess / (0.35 * max(float(np.median(x.sum(axis=1))) - q25, 1.0)), 0.05, 0.25))
        else:
            mean_prof = x.mean(axis=0)
            amb = 0.06 * np.median(x.sum(axis=1)) * (mean_prof / max(float(mean_prof.sum()), 1e-8))
            beta_glob = 0.12

        pairs = spatial.cKDTree(slide.coords).query_pairs(r=2.1 * pitch, output_type="ndarray")
        if pairs.size:
            r_idx, c_idx = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
            d = np.linalg.norm(slide.coords[r_idx] - slide.coords[c_idx], axis=1)
            w_iso = np.exp(-0.5 * (d / (0.85 * pitch)) ** 2)
            row_sum = np.bincount(r_idx, weights=w_iso, minlength=s_n)
            k_iso = sparse.csr_matrix((w_iso / np.maximum(row_sum[r_idx], 1e-12), (r_idx, c_idx)), shape=(s_n, s_n), dtype=np.float64)
            b_vec = np.where(row_sum > 1e-12, beta_glob, 0.0)
        else:
            k_iso = sparse.csr_matrix((s_n, s_n), dtype=np.float64)
            b_vec = np.zeros(s_n, dtype=np.float64)

        m_sc = (sparse.diags(1.0 - b_vec, format="csr") + sparse.diags(b_vec, format="csr") @ k_iso).tocsr()
        x_sub = np.maximum(x - 0.85 * amb[None, :], 0.0)
        lhs = (m_sc.T @ m_sc + 0.04 * sparse.eye(s_n, format="csr")).tocsc()
        rhs = m_sc.T @ x_sub
        x_clean = np.maximum(sp_linalg.spsolve(lhs, rhs), 0.0)
        if x_clean.ndim == 1:
            x_clean = x_clean[:, None]

        clean = copy.copy(slide)
        clean.counts = x_clean
        return self.solve_slide(clean, np.full(s_n, self.n_hat), tau_w=0.15)

    def evaluate_ablation_suite(self, slide: SpatialSlide, seed: int = 42, include_oracle: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        n0 = np.full(slide.coords.shape[0], self.n_hat)
        n1, st1, _ = self._prior_targets(slide, True, False)
        _, st2, plip2 = self._prior_targets(slide, False, True)
        n4, st4, plip4 = self._prior_targets(slide, True, True)
        n5, st5, plip5 = self._prior_targets(slide, True, True, rng=np.random.default_rng(seed + 999))

        m4_kw = dict(tau_w=self.tau, f_strata=st4, p_plip=plip4, adj=slide.adj_gated, graph_w=0.45)
        out = {
            "Ext_NNLS": self.solve_nnls(slide),
            "Ext_SpotClean_2Step": self.solve_spotclean_twostep(slide),
            "M0_Baseline": self.solve_slide(slide, n0, tau_w=0.15),
            "M1_Cellpose_Prior": self.solve_slide(slide, n1, tau_w=self.tau, f_strata=st1),
            "M2_PLIP_Prior": self.solve_slide(slide, n0, tau_w=0.25, f_strata=st2, p_plip=plip2),
            "M3_Isotropic_Graph": self.solve_slide(slide, n0, tau_w=0.15, adj=slide.adj_iso, graph_w=0.45),
            "M4_Morpho_Bayesian": self.solve_slide(slide, n4, mix_op=heuristic_mix_op(slide), **m4_kw),
        }
        if include_oracle and slide.mix_true is not None:
            out["M4_Oracle_Mixing"] = self.solve_slide(slide, n4, mix_op=slide.mix_true, **m4_kw)
        out["M5_Permuted_Control"] = self.solve_slide(slide, n5, tau_w=self.tau, f_strata=st5, p_plip=plip5)
        return out
