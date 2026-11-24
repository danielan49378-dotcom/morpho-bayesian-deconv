"""Classical Negative Binomial MAP deconvolution engine (M0–M5 & M4_Oracle_Mixing)."""

from __future__ import annotations

import math
import numpy as np

from morpho_deconv.graphs import heuristic_mix_op
from morpho_deconv.types import STRATUM_MASK, SpatialSlide


class MorphoBayesianDeconvolver:
    """Negative binomial MAP deconvolution engine with empirical Bayes prior calibration."""

    def __init__(
        self,
        ref_g: np.ndarray,
        stratum_mask: np.ndarray | None = None,
        nb_alpha: float = 10.0,
        n_hat: float = 8.0,
    ):
        self.ref_g = np.asarray(ref_g, dtype=np.float64)
        self.n_types, self.n_genes = self.ref_g.shape
        self.stratum_mask = (
            np.asarray(stratum_mask, dtype=np.float64)
            if stratum_mask is not None
            else STRATUM_MASK
        )
        if self.stratum_mask.shape[1] != self.n_types:
            raise ValueError(
                f"stratum_mask has {self.stratum_mask.shape[1]} types, expected {self.n_types}"
            )
        self.nb_alpha = nb_alpha
        self.n_hat = n_hat
        self.tau = 2.5
        self.umi_scale = 1.0
        self.pinv: np.ndarray | None = None
        self.ridge_w: np.ndarray | None = None
        self.ridge_b: np.ndarray | None = None
        self.train_anchor_w: list[np.ndarray] = []

    def fit_training_priors(self, train_slides: list[SpatialSlide]) -> None:
        n_all = np.concatenate([s.n_tilde for s in train_slides])
        disp = max(float(np.var(n_all, ddof=1)) / max(float(np.mean(n_all)), 1e-6), 0.25)
        self.tau = float(np.clip(1.2 / disp, 1.8, 6.0))

        umis = np.concatenate([s.counts.sum(axis=1) for s in train_slides])
        ref_sum = float(np.mean(self.ref_g.sum(axis=1)))
        self.umi_scale = float(np.median(umis) / max(float(np.mean(n_all)) * ref_sum, 1e-6))

        g_sc = self.ref_g * self.umi_scale
        self.pinv = np.linalg.solve(g_sc @ g_sc.T + 1.5 * np.eye(self.n_types), g_sc).T

        x_list, y_list = [], []
        self.train_anchor_w = []
        for s in train_slides:
            w_anchor, p_anchor = self.solve_slide(s, s.n_tilde, tau_w=self.tau, f_strata=s.strata, n_iters=90)
            self.train_anchor_w.append(w_anchor)
            lp = np.log(np.clip(p_anchor, 1e-4, 1.0))
            lp -= lp.mean(axis=1, keepdims=True)
            x_list.append(s.plip_pca)
            y_list.append(lp)

        x_tr, y_tr = np.vstack(x_list), np.vstack(y_list)
        reg = 0.35 * x_tr.shape[0] * np.eye(x_tr.shape[1])
        self.ridge_w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)
        self.ridge_b = y_tr.mean(axis=0, keepdims=True)

    def _prior_targets(
        self,
        slide: SpatialSlide,
        use_strata: bool,
        use_plip: bool,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        n_t = slide.n_tilde.copy()
        strata = slide.strata.copy()
        pca = slide.plip_pca.copy()

        if rng is not None:
            idx = rng.permutation(n_t.shape[0])
            n_t, strata, pca = n_t[idx], strata[idx], pca[idx]

        f_strata = strata if use_strata else None

        p_plip = None
        if use_plip and self.ridge_w is not None:
            logits = pca @ self.ridge_w + self.ridge_b
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            p_plip = exp_l / exp_l.sum(axis=1, keepdims=True)

        return n_t, f_strata, p_plip

    def solve_slide(
        self,
        slide: SpatialSlide,
        n_target: np.ndarray,
        tau_w: float,
        f_strata: np.ndarray | None = None,
        p_plip: np.ndarray | None = None,
        adj: np.ndarray | None = None,
        graph_w: float = 0.0,
        mix_op: np.ndarray | None = None,
        n_iters: int = 115,
    ) -> tuple[np.ndarray, np.ndarray]:
        """MAP solve. `mix_op` (S x S) maps somatic to captured abundances: w_eff = mix_op @ w."""
        x = slide.counts.astype(np.float64)
        s_spots, g_genes = x.shape
        g_ref = self.ref_g * self.umi_scale
        alpha = self.nb_alpha
        n_col = n_target[:, None]
        smask = self.stratum_mask

        mean_prof = x.mean(axis=0, keepdims=True)
        mean_prof /= max(float(mean_prof.sum()), 1e-8)
        s_bg = 0.12 * np.median(x.sum(axis=1)) / g_genes * (0.5 + 0.5 * g_genes * mean_prof)

        if self.pinv is not None:
            w0 = np.maximum((x - s_bg) @ self.pinv, 1e-2)
            w0 = w0 / (w0.sum(axis=1, keepdims=True) + 1e-8) * n_col
        else:
            w0 = np.repeat(n_col / self.n_types, self.n_types, axis=1)

        u = np.log(np.clip(w0, 1e-3, 200.0))
        v = np.zeros((s_spots, 1), dtype=np.float64)
        mu_u, vu_u = np.zeros_like(u), np.zeros_like(u)
        mu_v, vu_v = np.zeros_like(v), np.zeros_like(v)

        w_scale = 0.10 * g_genes * tau_w
        v_scale = 0.25 * g_genes
        s_scale = 0.14 * g_genes * min(tau_w, 2.5)
        p_scale = 0.16 * g_genes
        g_scale = 0.14 * g_genes * graph_w

        for it in range(1, n_iters + 1):
            w = np.exp(np.clip(u, -8.0, 6.0))
            y = np.exp(np.clip(v, -1.5, 1.5))
            w_tot = w.sum(axis=1, keepdims=True) + 1e-12
            p = w / w_tot

            w_eff = mix_op @ w if mix_op is not None else w

            m = np.maximum(y * (w_eff @ g_ref + s_bg), 1e-8)
            dm = (x + alpha) / (m + alpha) - (x / m)

            grad_likelihood = y * (dm @ g_ref.T)
            if mix_op is not None:
                grad_likelihood = mix_op.T @ grad_likelihood

            grad_w = grad_likelihood + w_scale * 2.0 * (w_tot - n_col) / np.maximum(n_col, 0.5)
            grad_v = np.sum(dm * m, axis=1, keepdims=True) + 2.0 * v_scale * v

            if f_strata is not None:
                w_st = w @ smask.T + 1e-8
                grad_w += s_scale * ((1.0 / w_tot) - (f_strata / w_st)) @ smask

            if p_plip is not None:
                dp = p - p_plip
                grad_w += (p_scale / w_tot) * (dp - np.sum(p * dp, axis=1, keepdims=True))

            if adj is not None and graph_w > 0.0:
                p_nb = adj @ p
                dp_g = p - p_nb
                grad_w += (g_scale / w_tot) * (dp_g - np.sum(p * dp_g, axis=1, keepdims=True))

            gu = grad_w * w
            lr = 0.085 * (0.15 + 0.425 * (1.0 + math.cos(math.pi * it / n_iters)))
            mu_u = 0.88 * mu_u + 0.12 * gu
            vu_u = 0.995 * vu_u + 0.005 * (gu ** 2)
            mu_v = 0.88 * mu_v + 0.12 * grad_v
            vu_v = 0.995 * vu_v + 0.005 * (grad_v ** 2)

            step = lr * math.sqrt(1.0 - 0.995 ** it) / (1.0 - 0.88 ** it)
            u -= step * mu_u / (np.sqrt(vu_u) + 1e-8)
            v -= step * mu_v / (np.sqrt(vu_v) + 1e-8)

        w_est = np.exp(np.clip(u, -8.0, 6.0))
        if adj is not None and graph_w > 0.0:
            w_est = (1.0 - 0.5 * graph_w) * w_est + (0.5 * graph_w) * (adj @ w_est)
            if tau_w > 1.0:
                p_sm = w_est / np.maximum(w_est.sum(axis=1, keepdims=True), 1e-12)
                w_est = p_sm * (0.80 * w_est.sum(axis=1) + 0.20 * n_target)[:, None]

        p_est = w_est / np.maximum(w_est.sum(axis=1, keepdims=True), 1e-12)
        return w_est, p_est

    def evaluate_ablation_suite(
        self, slide: SpatialSlide, seed: int = 42, include_oracle: bool = True
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        n0 = np.full(slide.coords.shape[0], self.n_hat)
        n1, st1, _ = self._prior_targets(slide, use_strata=True, use_plip=False)
        _, st2, plip2 = self._prior_targets(slide, use_strata=False, use_plip=True)
        n4, st4, plip4 = self._prior_targets(slide, use_strata=True, use_plip=True)
        n5, st5, plip5 = self._prior_targets(slide, True, True, rng=np.random.default_rng(seed + 999))

        m4_kwargs = dict(tau_w=self.tau, f_strata=st4, p_plip=plip4, adj=slide.adj_gated, graph_w=0.45)
        out = {
            "M0_Baseline": self.solve_slide(slide, n0, tau_w=0.15),
            "M1_Cellpose_Prior": self.solve_slide(slide, n1, tau_w=self.tau, f_strata=st1),
            "M2_PLIP_Prior": self.solve_slide(slide, n0, tau_w=0.25, f_strata=st2, p_plip=plip2),
            "M3_Isotropic_Graph": self.solve_slide(slide, n0, tau_w=0.15, adj=slide.adj_iso, graph_w=0.45),
            "M4_Morpho_Bayesian": self.solve_slide(slide, n4, mix_op=heuristic_mix_op(slide), **m4_kwargs),
        }
        if include_oracle and slide.mix_true is not None:
            # Upper bound only: uses the simulator's TRUE mixing operator. Never a valid method.
            out["M4_Oracle_Mixing"] = self.solve_slide(slide, n4, mix_op=slide.mix_true, **m4_kwargs)
        out["M5_Permuted_Control"] = self.solve_slide(slide, n5, tau_w=self.tau, f_strata=st5, p_plip=plip5)
        return out
