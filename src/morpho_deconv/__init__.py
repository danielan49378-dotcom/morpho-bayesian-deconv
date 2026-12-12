"""Morpho-Bayesian spatial transcriptomics deconvolution and physical count debleeding (`morpho-deconv`)."""

from morpho_deconv.baselines import evaluate_external_baselines, solve_cell2loc_nb, solve_rctd_poisson_ln, solve_tangram_kl
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import (
    analyze_spatial_ligand_receptor_crosstalk,
    build_deconvolved_anndata,
    compute_permeabilization_integrity_score,
    extract_transport_matrix,
    generate_clinical_qc_report,
    reconstruct_somatic_counts,
)
from morpho_deconv.graphs import build_spatial_graphs, directional_tortuosity_barrier, fit_project_pca, heuristic_mix_op
from morpho_deconv.learned import LearnedBleedModel, LearnedDeconvolver, SlideTensors, build_slide_tensors
from morpho_deconv.types import CELL_TYPES, LINEAGE_MAP, STRATUM_MASK, SpatialSlide
from morpho_deconv.vision import deconvolve_he_beer_lambert

__version__ = "6.0.0"
__all__ = [
    "__version__", "CELL_TYPES", "LINEAGE_MAP", "STRATUM_MASK", "SpatialSlide",
    "deconvolve_he_beer_lambert", "directional_tortuosity_barrier",
    "fit_project_pca", "build_spatial_graphs", "heuristic_mix_op",
    "MorphoBayesianDeconvolver", "SlideTensors", "build_slide_tensors",
    "LearnedBleedModel", "LearnedDeconvolver",
    "solve_rctd_poisson_ln", "solve_tangram_kl", "solve_cell2loc_nb", "evaluate_external_baselines",
    "extract_transport_matrix", "reconstruct_somatic_counts",
    "compute_permeabilization_integrity_score", "generate_clinical_qc_report",
    "analyze_spatial_ligand_receptor_crosstalk", "build_deconvolved_anndata",
]
