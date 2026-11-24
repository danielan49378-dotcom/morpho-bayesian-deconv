"""Morpho-Bayesian Deconvolution with Learned Lateral mRNA Diffusion.

Public API for simulation benchmarks, classical/learned deconvolution,
real 10x Visium / AnnData ingestion, H&E vision extraction, and diagnostics.
"""

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca, heuristic_mix_op
from morpho_deconv.learned import LearnedBleedModel, LearnedDeconvolver, SlideTensors, build_slide_tensors
from morpho_deconv.types import (
    CELL_TYPES,
    HEURISTIC_BLEED_RATE,
    LEARNED_MODEL_NAMES,
    LINEAGE_MAP,
    RNA_BIOMASS,
    STRATUM_MASK,
    SpatialSlide,
    area_normalized_count,
)

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "CELL_TYPES",
    "LINEAGE_MAP",
    "RNA_BIOMASS",
    "STRATUM_MASK",
    "HEURISTIC_BLEED_RATE",
    "LEARNED_MODEL_NAMES",
    "SpatialSlide",
    "area_normalized_count",
    "fit_project_pca",
    "build_spatial_graphs",
    "heuristic_mix_op",
    "MorphoBayesianDeconvolver",
    "SlideTensors",
    "build_slide_tensors",
    "LearnedBleedModel",
    "LearnedDeconvolver",
]
