"""Zero-leakage, simplex-conservation, and determinism tests for external published baselines."""

from __future__ import annotations

import copy
import numpy as np

from morpho_deconv.baselines import evaluate_external_baselines
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.simulator import simulate_cohort


def _poison_truth(slide):
    s = copy.deepcopy(slide)
    s.w_true = np.full_like(s.w_true, np.nan)
    s.p_true = np.full_like(s.p_true, np.nan)
    s.bleed_rate_true = np.full_like(s.bleed_rate_true, np.nan)
    s.mix_true = np.full_like(s.mix_true, np.nan)
    s.is_plaque = np.zeros_like(s.is_plaque)
    s.is_boundary = np.zeros_like(s.is_boundary)
    s.regions = np.full_like(s.regions, "POISONED")
    return s


def test_external_baselines_zero_leakage_and_simplex():
    ref_obs, cohort = simulate_cohort(n_spots=48, n_genes=45, seed=19)
    train_slides, test_clean = cohort[:3], cohort[3]
    fit_project_pca(train_slides, test_clean, k=8)
    for s in cohort:
        build_spatial_graphs(s)

    classical = MorphoBayesianDeconvolver(ref_obs)
    classical.fit_training_priors(train_slides)
    test_poison = _poison_truth(test_clean)

    out_c = evaluate_external_baselines(test_clean, classical.ref_g, umi_scale=classical.umi_scale, seed=7)
    out_p = evaluate_external_baselines(test_poison, classical.ref_g, umi_scale=classical.umi_scale, seed=7)

    assert set(out_c.keys()) == {"Ext_Tangram_KL", "Ext_RCTD_PoissonLN", "Ext_Cell2loc_NB"}
    for name in out_c:
        wc, pc = out_c[name]
        wp, pp = out_p[name]
        assert np.all(np.isfinite(wc)) and np.all(wc >= 0.0)
        assert np.all((pc >= 0.0) & (pc <= 1.0))
        np.testing.assert_allclose(pc.sum(axis=1), 1.0, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(wc, wp, rtol=0.0, atol=1e-6, err_msg=f"Leakage in {name}")
        np.testing.assert_allclose(pc, pp, rtol=0.0, atol=1e-6, err_msg=f"Leakage in {name}")
