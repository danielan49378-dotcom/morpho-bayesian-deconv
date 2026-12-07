"""Automated scientific-validity tests: zero leakage, unified physics, conservation, determinism."""

from __future__ import annotations

import copy
import numpy as np
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca, heuristic_mix_op
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.simulator import simulate_cohort
from morpho_deconv.types import STRATUM_MASK


def _prepare_tiny_fold(seed: int = 123):
    ref_obs, cohort = simulate_cohort(n_spots=64, n_genes=60, seed=seed)
    train_slides = cohort[:3]
    test_slide = cohort[3]
    fit_project_pca(train_slides, test_slide, k=8)
    for s in cohort:
        build_spatial_graphs(s)
    return ref_obs, train_slides, test_slide


def _poison_ground_truth(slide):
    """Overwrites all ground-truth fields with extreme adversarial values / NaNs."""
    s = copy.deepcopy(slide)
    s.w_true = np.full_like(s.w_true, np.nan)
    s.p_true = np.full_like(s.p_true, np.nan)
    s.bleed_rate_true = np.full_like(s.bleed_rate_true, np.nan)
    s.mix_true = np.full_like(s.mix_true, np.nan)
    s.is_plaque = np.zeros_like(s.is_plaque)
    s.is_boundary = np.zeros_like(s.is_boundary)
    s.regions = np.full_like(s.regions, "POISONED")
    return s


def test_zero_ground_truth_leakage_classical_and_learned():
    """Asserts every non-oracle model is bitwise-invariant to poisoning all simulator truth fields."""
    ref_obs, train_clean, test_clean = _prepare_tiny_fold(seed=11)
    train_poison = [_poison_ground_truth(s) for s in train_clean]
    test_poison = _poison_ground_truth(test_clean)

    # 1. Classical M0-M4 + M5
    m_clean = MorphoBayesianDeconvolver(ref_obs)
    m_clean.fit_training_priors(train_clean)
    out_clean = m_clean.evaluate_ablation_suite(test_clean, seed=7, include_oracle=False)

    m_poison = MorphoBayesianDeconvolver(ref_obs)
    m_poison.fit_training_priors(train_poison)
    out_poison = m_poison.evaluate_ablation_suite(test_poison, seed=7, include_oracle=False)

    assert "Ext_NNLS" in out_clean and "Ext_SpotClean_2Step" in out_clean
    for name in out_clean:
        np.testing.assert_allclose(out_clean[name][0], out_poison[name][0], rtol=0.0, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(out_clean[name][1], out_poison[name][1], rtol=0.0, atol=1e-12, err_msg=name)

    # 2. Learned M6_Learned_MorphoKernel
    ref_scaled = m_clean.ref_g * m_clean.umi_scale
    tr_t_clean = [build_slide_tensors(s, w0) for s, w0 in zip(train_clean, m_clean.train_anchor_w)]
    te_t_clean = build_slide_tensors(test_clean, out_clean["M1_Cellpose_Prior"][0])
    assert te_t_clean.adj_gated.is_sparse, "adj_gated must be stored as a sparse tensor"
    dec_clean = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=40, test_iters=30, seed=5, device="cpu").fit(tr_t_clean)
    res_clean = dec_clean.infer(te_t_clean, n_post=50)

    tr_t_poison = [build_slide_tensors(s, w0) for s, w0 in zip(train_poison, m_poison.train_anchor_w)]
    te_t_poison = build_slide_tensors(test_poison, out_poison["M1_Cellpose_Prior"][0])
    dec_poison = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=40, test_iters=30, seed=5, device="cpu").fit(tr_t_poison)
    res_poison = dec_poison.infer(te_t_poison, n_post=50)

    for key in ("w_mean", "p_mean", "p_lo", "p_hi", "beta"):
        np.testing.assert_allclose(res_clean[key], res_poison[key], rtol=0.0, atol=1e-6, err_msg=f"Leakage in {key}")


def test_unified_train_eval_forward_physics():
    """Asserts spot_beta, edge_kernel, and capture_tissue are strictly identical in train() vs eval()."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=17)
    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(train_slides)
    ref_scaled = classical.ref_g * classical.umi_scale

    tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
    te_t = build_slide_tensors(test_slide, classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=2.0, n_iters=20)[0])
    dec = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=35, test_iters=25, seed=9, device="cpu").fit(tr_t)
    dec._standardize(te_t)
    assert dec.model is not None

    w_probe = torch.exp(te_t.init_logw)
    with torch.no_grad():
        dec.model.train(True)
        b_tr = dec.model.spot_beta(te_t).clone()
        k_tr = dec.model.edge_kernel(te_t).clone()
        c_tr = dec.model.capture_tissue(w_probe, te_t).clone()

        dec.model.eval()
        b_ev = dec.model.spot_beta(te_t).clone()
        k_ev = dec.model.edge_kernel(te_t).clone()
        c_ev = dec.model.capture_tissue(w_probe, te_t).clone()

    torch.testing.assert_close(b_tr, b_ev, rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_tr, k_ev, rtol=0.0, atol=0.0)
    torch.testing.assert_close(c_tr, c_ev, rtol=0.0, atol=0.0)


def test_probability_simplex_mass_conservation_and_ci_bounds():
    """Verifies row-stochastic mixing operators, simplex conservation, and valid HPD CI ordering."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=23)
    mix_h = heuristic_mix_op(test_slide)
    np.testing.assert_allclose(mix_h.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(mix_h >= -1e-12)
    np.testing.assert_allclose(test_slide.adj_gated.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(test_slide.adj_iso.sum(axis=1), 1.0, atol=1e-10)

    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(train_slides)
    outs = classical.evaluate_ablation_suite(test_slide, seed=23, include_oracle=False)
    for name, (w, p) in outs.items():
        assert np.all(np.isfinite(w)) and np.all(w >= 0.0), name
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9, err_msg=name)
        assert np.all((p >= 0.0) & (p <= 1.0)), name

    ref_scaled = classical.ref_g * classical.umi_scale
    tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
    te_t = build_slide_tensors(test_slide, outs["M1_Cellpose_Prior"][0])
    dec = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=40, test_iters=30, seed=23, device="cpu").fit(tr_t)
    res = dec.infer(te_t, n_post=100)

    p_mean, p_lo, p_hi, beta = res["p_mean"], res["p_lo"], res["p_hi"], res["beta"]
    np.testing.assert_allclose(p_mean.sum(axis=1), 1.0, atol=1e-5)
    assert np.all((p_lo >= 0.0) & (p_lo <= p_hi) & (p_hi <= 1.0))
    assert np.all((beta >= 0.0) & (beta <= 0.42))

    # Row-stochasticity of learned capture_tissue on constant field w = 1
    assert dec.model is not None
    with torch.no_grad():
        ones = torch.ones((te_t.n_tissue, 3), dtype=te_t.counts_t.dtype)
        cap_ones = dec.model.capture_tissue(ones, te_t)
    torch.testing.assert_close(cap_ones, ones, atol=1e-5, rtol=0.0)


def test_deterministic_reproducibility():
    """Asserts identical seeds produce identical learned outputs."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=31)
    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(train_slides)
    ref_scaled = classical.ref_g * classical.umi_scale
    w0_test = classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=2.0, n_iters=20)[0]

    def _run():
        tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
        te_t = build_slide_tensors(test_slide, w0_test)
        dec = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=35, test_iters=25, seed=99, device="cpu").fit(tr_t)
        return dec.infer(te_t, n_post=60)

    r1, r2 = _run(), _run()
    for k in ("w_mean", "p_mean", "p_lo", "p_hi", "beta"):
        np.testing.assert_allclose(r1[k], r2[k], rtol=0.0, atol=1e-6)


def test_isolated_spot_mass_conservation():
    """Asserts row-stochastic mass conservation holds even when a slide has detached/isolated tissue spots."""
    ref_obs, cohort = simulate_cohort(n_spots=48, n_genes=40, seed=55)
    cohort[3].coords[0] = np.array([-5000.0, -5000.0])  # detach spot 0 beyond 2.1 * pitch
    fit_project_pca(cohort[:3], cohort[3], k=8)
    for s in cohort:
        build_spatial_graphs(s)

    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(cohort[:3])
    w_sc, p_sc = classical.solve_spotclean_twostep(cohort[3])
    assert np.all(np.isfinite(w_sc)) and np.allclose(p_sc.sum(axis=1), 1.0, atol=1e-9)

    tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(cohort[:3], classical.train_anchor_w)]
    te_t = build_slide_tensors(cohort[3], w_sc)
    assert float(te_t.has_tt_nb[0]) == 0.0
    dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, STRATUM_MASK, mode="learned", train_iters=25, test_iters=20, seed=3, device="cpu").fit(tr_t)
    res = dec.infer(te_t, n_post=50)
    np.testing.assert_allclose(res["p_mean"].sum(axis=1), 1.0, atol=1e-5)

    assert dec.model is not None
    with torch.no_grad():
        ones = torch.ones((te_t.n_tissue, 3), dtype=te_t.counts_t.dtype)
        cap_ones = dec.model.capture_tissue(ones, te_t)
    torch.testing.assert_close(cap_ones, ones, atol=1e-5, rtol=0.0)
