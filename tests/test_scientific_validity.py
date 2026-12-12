"""Automated scientific-validity tests: zero leakage, open-boundary mass conservation, stain physics, debleeding."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np
from scipy import sparse
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import (
    build_deconvolved_anndata,
    compute_permeabilization_integrity_score,
    extract_transport_matrix,
    generate_clinical_qc_report,
    reconstruct_somatic_counts,
)
from morpho_deconv.graphs import build_spatial_graphs, directional_tortuosity_barrier, fit_project_pca, heuristic_mix_op
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.simulator import simulate_cohort
from morpho_deconv.types import CELL_TYPES, STRATUM_MASK
from morpho_deconv.vision import compute_eosin_structure_tensor, deconvolve_he_beer_lambert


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
    out_poison = m_clean_p = m_poison.evaluate_ablation_suite(test_poison, seed=7, include_oracle=False)

    assert "Ext_NNLS" in out_clean and "Ext_SpotClean_2Step" in out_clean
    for name in out_clean:
        np.testing.assert_allclose(out_clean[name][0], out_poison[name][0], rtol=0.0, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(out_clean[name][1], out_poison[name][1], rtol=0.0, atol=1e-12, err_msg=name)

    # 2. Learned M6_Learned_MorphoKernel (v4.0 porous-media open-boundary)
    ref_scaled = m_clean.ref_g * m_clean.umi_scale
    tr_t_clean = [build_slide_tensors(s, w0) for s, w0 in zip(train_clean, m_clean.train_anchor_w)]
    te_t_clean = build_slide_tensors(test_clean, out_clean["M1_Cellpose_Prior"][0])
    assert te_t_clean.adj_gated.is_sparse, "adj_gated must be stored as a sparse tensor"
    assert sparse.issparse(test_clean.adj_gated), "SpatialSlide.adj_gated must be O(|E|) sparse CSR"

    dec_clean = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=45, test_iters=35, seed=5, device="cpu").fit(tr_t_clean)
    res_clean = dec_clean.infer(te_t_clean, n_post=50)

    tr_t_poison = [build_slide_tensors(s, w0) for s, w0 in zip(train_poison, m_poison.train_anchor_w)]
    te_t_poison = build_slide_tensors(test_poison, m_clean_p["M1_Cellpose_Prior"][0])
    dec_poison = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=45, test_iters=35, seed=5, device="cpu").fit(tr_t_poison)
    res_poison = dec_poison.infer(te_t_poison, n_post=50)

    for key in ("w_mean", "p_mean", "p_lo", "p_hi", "beta", "glass_loss_frac", "gene_mobility", "lfsr"):
        np.testing.assert_allclose(res_clean[key], res_poison[key], rtol=0.0, atol=1e-6, err_msg=f"Leakage in {key}")


def test_unified_train_eval_forward_physics():
    """Asserts spot_beta, unified_edge_kernel, and capture_all are strictly identical in train() vs eval()."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=17)
    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(train_slides)
    ref_scaled = classical.ref_g * classical.umi_scale

    tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
    te_t = build_slide_tensors(test_slide, classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=2.0, n_iters=20)[0])
    dec = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=40, test_iters=30, seed=9, device="cpu").fit(tr_t)
    dec._standardize(te_t)
    assert dec.model is not None

    w_probe = torch.exp(te_t.init_logw)
    with torch.no_grad():
        dec.model.train(True)
        b_tr = dec.model.spot_beta(te_t).clone()
        k_tr = dec.model.unified_edge_kernel(te_t).clone()
        c_tr = dec.model.capture_all(w_probe, te_t).clone()

        dec.model.eval()
        b_ev = dec.model.spot_beta(te_t).clone()
        k_ev = dec.model.unified_edge_kernel(te_t).clone()
        c_ev = dec.model.capture_all(w_probe, te_t).clone()

    torch.testing.assert_close(b_tr, b_ev, rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_tr, k_ev, rtol=0.0, atol=0.0)
    torch.testing.assert_close(c_tr, c_ev, rtol=0.0, atol=0.0)


def test_open_boundary_mass_conservation_and_ci_bounds():
    """Verifies sparse operators, column-stochastic tissue+glass conservation, and valid HPD CI / lfsr bounds."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=23)
    mix_h = heuristic_mix_op(test_slide)
    assert sparse.issparse(mix_h) and sparse.issparse(test_slide.adj_gated) and sparse.issparse(test_slide.adj_iso)
    np.testing.assert_allclose(np.asarray(mix_h.sum(axis=1)).ravel(), 1.0, atol=1e-10)
    assert np.all(mix_h.data >= -1e-12)
    np.testing.assert_allclose(np.asarray(test_slide.adj_gated.sum(axis=1)).ravel(), 1.0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(test_slide.adj_iso.sum(axis=1)).ravel(), 1.0, atol=1e-10)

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
    dec = LearnedDeconvolver(ref_scaled, STRATUM_MASK, mode="learned", train_iters=45, test_iters=35, seed=23, device="cpu").fit(tr_t)
    res = dec.infer(te_t, n_post=100)

    p_mean, p_lo, p_hi, beta, lfsr = res["p_mean"], res["p_lo"], res["p_hi"], res["beta"], res["lfsr"]
    np.testing.assert_allclose(p_mean.sum(axis=1), 1.0, atol=1e-5)
    assert np.all((p_lo >= 0.0) & (p_lo <= p_hi) & (p_hi <= 1.0))
    assert np.all((beta >= 0.0) & (beta <= 0.42))
    assert np.all((lfsr >= 0.0) & (lfsr <= 1.0))

    # Exact open-boundary molecular mass conservation across tissue U bare-glass for arbitrary somatic w & gene counts
    assert dec.model is not None
    with torch.no_grad():
        w_arb = torch.exp(te_t.init_logw)
        cap_all = dec.model.capture_all(w_arb, te_t)
        cap_t = dec.model.capture_tissue(w_arb, te_t)
        torch.testing.assert_close(cap_all[: te_t.n_tissue], cap_t, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cap_all.sum(dim=0), w_arb.sum(dim=0), atol=1e-4, rtol=1e-4)

        ref_eff = dec.model.ref * torch.exp(dec.model.gene_eff())[None, :]
        g_all = dec.model.expected_gene_counts_all(w_arb, te_t, ref_eff)
        g_somatic = w_arb @ ref_eff
        torch.testing.assert_close(g_all.sum(dim=0), g_somatic.sum(dim=0), atol=1e-3, rtol=1e-4)

    m_mat = extract_transport_matrix(dec, te_t)
    np.testing.assert_allclose(np.asarray(m_mat.sum(axis=0)).ravel(), 1.0, atol=1e-5)


def test_beer_lambert_stain_physics_and_anisotropic_tortuosity():
    """Verifies Beer-Lambert optical density porosity limits and Eosin structure-tensor barrier directionality."""
    glass = np.full((64, 64, 3), [244, 240, 244], dtype=np.uint8)
    dense_hem = np.full((64, 64, 3), [52, 34, 112], dtype=np.uint8)
    _, _, por_glass = deconvolve_he_beer_lambert(glass)
    h_dense, _, por_dense = deconvolve_he_beer_lambert(dense_hem)
    assert float(por_glass.mean()) > 0.98
    assert float(por_dense.mean()) < 0.45 and float(h_dense.mean()) > 0.40

    # Vertical Eosin myelin barrier (x-gradient dominates: J_xx >> J_yy)
    eos_barrier = np.zeros((64, 64), dtype=np.float32)
    eos_barrier[:, 28:36] = 1.0
    st_vec, coh = compute_eosin_structure_tensor(eos_barrier)
    assert coh > 0.85 and st_vec[0] > 10.0 * st_vec[2]

    src = np.array([[0.0, 0.0], [0.0, 0.0]])
    dst = np.array([[100.0, 0.0], [0.0, 100.0]])  # [0] perpendicular across barrier, [1] tangential along tract
    st_pair = np.vstack([st_vec, st_vec])
    tau = directional_tortuosity_barrier(src, dst, st_pair, st_pair)
    assert tau[0] > 0.80 and tau[1] < 0.05


def test_somatic_count_debleeding_and_spis_qc(tmp_path: Path):
    """Verifies strict non-negativity, zero hallucination, UMI conservation, and Clinical QC Report generation."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=41)
    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(train_slides)
    tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
    te_t = build_slide_tensors(test_slide, classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=2.0, n_iters=20)[0])
    dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, STRATUM_MASK, mode="learned", train_iters=45, test_iters=35, seed=41, device="cpu").fit(tr_t)
    res = dec.infer(te_t, n_post=60)

    # Zero out gene column 0 across tissue + glass to assert zero hallucination
    x_t = test_slide.counts.astype(np.float64).copy()
    x_g = test_slide.off_counts.astype(np.float64).copy()
    x_t[:, 0] = 0.0
    x_g[:, 0] = 0.0

    deb_no_amb = reconstruct_somatic_counts(dec, te_t, x_t, x_g, subtract_ambient=False)
    xs = deb_no_amb["counts_somatic"]
    assert np.all(xs >= 0.0)
    assert np.all(xs[:, 0] == 0.0)
    np.testing.assert_allclose(xs.sum(axis=0), x_t.sum(axis=0) + x_g.sum(axis=0), rtol=1e-5, atol=1e-5)

    deb_amb = reconstruct_somatic_counts(dec, te_t, x_t, x_g, subtract_ambient=True)
    np.testing.assert_allclose(
        deb_amb["counts_somatic"].sum(axis=0) + deb_amb["ambient_umis_removed"].sum(axis=0),
        x_t.sum(axis=0) + x_g.sum(axis=0),
        rtol=1e-5,
        atol=1e-5,
    )

    qc = compute_permeabilization_integrity_score(test_slide, res)
    assert 0.0 <= float(qc["SPIS_score"]) <= 100.0
    rep = generate_clinical_qc_report(test_slide, res, deb_amb, out_dir=tmp_path)
    assert (tmp_path / f"{test_slide.slide_id}_clinical_qc.json").exists()
    assert (tmp_path / f"{test_slide.slide_id}_clinical_qc_report.md").exists()
    loaded_json = json.loads((tmp_path / f"{test_slide.slide_id}_clinical_qc.json").read_text(encoding="utf-8"))
    assert abs(float(loaded_json["SPIS_score"]) - float(qc["SPIS_score"])) < 1e-6
    adata = build_deconvolved_anndata(test_slide, res, CELL_TYPES, counts_somatic=deb_amb["counts_somatic"])
    assert "counts_debled" in adata.layers and "cell_type_lfsr" in adata.obsm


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
    for k in ("w_mean", "p_mean", "p_lo", "p_hi", "beta", "lfsr"):
        np.testing.assert_allclose(r1[k], r2[k], rtol=0.0, atol=1e-6)


def test_isolated_spot_mass_conservation():
    """Asserts open-boundary mass conservation holds even when a slide has detached/isolated tissue spots."""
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
    assert float(te_t.has_any_nb[0]) == 0.0
    dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, STRATUM_MASK, mode="learned", train_iters=30, test_iters=25, seed=3, device="cpu").fit(tr_t)
    res = dec.infer(te_t, n_post=50)
    np.testing.assert_allclose(res["p_mean"].sum(axis=1), 1.0, atol=1e-5)

    assert dec.model is not None
    with torch.no_grad():
        ones = torch.ones((te_t.n_tissue, 3), dtype=te_t.counts_t.dtype)
        cap_all = dec.model.capture_all(ones, te_t)
    torch.testing.assert_close(cap_all.sum(dim=0), ones.sum(dim=0), atol=1e-4, rtol=1e-4)


def test_cross_platform_and_pan_organ_eb_gates_zero_leakage():
    """Verifies Gate A (platform bias warm-start) and Gate B (strata confusion NNLS) are strictly leak-free."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=67)
    rng = np.random.default_rng(7)
    # Induce severe synthetic platform shift (sigma ~ 1.4) in observable counts relative to ref_obs
    shift = np.exp(rng.normal(0.0, 1.4, size=ref_obs.shape[1]))
    ref_shifted = np.maximum(ref_obs / shift[None, :], 1e-4)
    # Induce severe strata mislabeling in observable train/test slides
    for s in train_slides + [test_slide]:
        s.strata = np.roll(s.strata, 1, axis=1)

    cl1 = MorphoBayesianDeconvolver(ref_shifted)
    cl1.fit_training_priors(train_slides)
    tr1 = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, cl1.train_anchor_w)]
    te1 = build_slide_tensors(test_slide, cl1.solve_slide(test_slide, test_slide.n_tilde, tau_w=2.0, n_iters=15)[0])
    dec1 = LearnedDeconvolver(cl1.ref_g * cl1.umi_scale, STRATUM_MASK, mode="learned", train_iters=35, test_iters=25, seed=11, device="cpu").fit(tr1)
    assert dec1._plat_spread >= 0.85 and dec1._strata_l1 >= 0.30
    res1 = dec1.infer(te1, n_post=40)

    # Corrupt all test & train ground truth fields with NaN -> must produce bitwise-identical output
    train_nan, test_nan = copy.deepcopy(train_slides), copy.deepcopy(test_slide)
    for s in train_nan + [test_nan]:
        s.w_true[:] = np.nan
        s.p_true[:] = np.nan
        s.bleed_rate_true[:] = np.nan
    cl2 = MorphoBayesianDeconvolver(ref_shifted)
    cl2.fit_training_priors(train_nan)
    tr2 = [build_slide_tensors(s, w0) for s, w0 in zip(train_nan, cl2.train_anchor_w)]
    te2 = build_slide_tensors(test_nan, cl2.solve_slide(test_nan, test_nan.n_tilde, tau_w=2.0, n_iters=15)[0])
    dec2 = LearnedDeconvolver(cl2.ref_g * cl2.umi_scale, STRATUM_MASK, mode="learned", train_iters=35, test_iters=25, seed=11, device="cpu").fit(tr2)
    res2 = dec2.infer(te2, n_post=40)
    for k in ("w_mean", "p_mean", "beta", "lfsr"):
        np.testing.assert_allclose(res1[k], res2[k], rtol=0.0, atol=1e-6)


def test_biophysical_ablation_hooks():
    """Verifies ablation switches cleanly disable gene mobility and open-boundary glass sink while keeping conservation."""
    ref_obs, train_slides, test_slide = _prepare_tiny_fold(seed=73)
    cl = MorphoBayesianDeconvolver(ref_obs)
    cl.fit_training_priors(train_slides)
    tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, cl.train_anchor_w)]
    te_t = build_slide_tensors(test_slide, cl.solve_slide(test_slide, test_slide.n_tilde, tau_w=2.0, n_iters=15)[0])
    base = LearnedDeconvolver(cl.ref_g * cl.umi_scale, STRATUM_MASK, mode="none", train_iters=30, test_iters=25, seed=5, device="cpu").fit_stage1(tr_t)

    d_nm = base.clone_for_mode("learned", ablate_gene_mobility=True).fit_stage2_kernel(tr_t)
    r_nm = d_nm.infer(te_t, n_post=40)
    np.testing.assert_allclose(r_nm["gene_mobility"], 1.0, atol=1e-6)

    d_cb = base.clone_for_mode("learned", ablate_open_boundary=True).fit_stage2_kernel(tr_t)
    r_cb = d_cb.infer(te_t, n_post=40)
    np.testing.assert_allclose(r_cb["glass_loss_frac"], 0.0, atol=1e-6)
    with torch.no_grad():
        ones = torch.ones((te_t.n_tissue, 3), dtype=te_t.counts_t.dtype)
        cap = d_cb.model.capture_all(ones, te_t)
    torch.testing.assert_close(cap[: te_t.n_tissue].sum(dim=0), ones.sum(dim=0), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(cap[te_t.n_tissue :].sum(), torch.tensor(0.0, dtype=cap.dtype), atol=1e-5, rtol=1e-5)
