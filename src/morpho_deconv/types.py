"""Core domain definitions, taxonomy constants, and slide data containers."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


CELL_TYPES: list[str] = [
    "Ctx_L2_3_IT", "Ctx_L4_IT", "Ctx_L5_IT", "Ctx_L5_PT",
    "Ctx_L6_CT", "Ctx_L6_IT", "Ctx_L6b",
    "Hpf_CA1_Pyr", "Hpf_CA2_Pyr", "Hpf_CA3_Pyr",
    "Hpf_DG_Granule", "Hpf_Subiculum_Exc",
    "Inh_Pvalb", "Inh_Sst", "Inh_Sst_Chodl", "Inh_Vip", "Inh_Lamp5_Sncg",
    "Astro_Homeostatic", "Astro_Reactive_Gfap",
    "Microglia_Homeostatic", "Microglia_DAM_Stage1", "Microglia_DAM_Stage2",
    "Oligo_Mature", "OPC",
    "Endothelial", "VLMC_Pericyte",
    "Lymphoid_T_B",
]

LINEAGE_MAP: dict[str, str] = {
    **{ct: "Excitatory_Cortical" for ct in CELL_TYPES[:7]},
    **{ct: "Excitatory_Hippocampal" for ct in CELL_TYPES[7:12]},
    **{ct: "Inhibitory_GABAergic" for ct in CELL_TYPES[12:17]},
    "Astro_Homeostatic": "Astrocyte",
    "Astro_Reactive_Gfap": "Astrocyte",
    "Microglia_Homeostatic": "Homeostatic_Microglia",
    "Microglia_DAM_Stage1": "DAM_Myeloid",
    "Microglia_DAM_Stage2": "DAM_Myeloid",
    "Oligo_Mature": "Oligodendrocyte",
    "OPC": "Oligodendrocyte",
    "Endothelial": "Vascular",
    "VLMC_Pericyte": "Vascular",
    "Lymphoid_T_B": "Lymphoid",
}

RNA_BIOMASS: dict[str, float] = {
    "Ctx_L2_3_IT": 4.2, "Ctx_L4_IT": 4.0, "Ctx_L5_IT": 4.8, "Ctx_L5_PT": 5.5,
    "Ctx_L6_CT": 4.1, "Ctx_L6_IT": 4.0, "Ctx_L6b": 3.8,
    "Hpf_CA1_Pyr": 5.2, "Hpf_CA2_Pyr": 5.0, "Hpf_CA3_Pyr": 5.4,
    "Hpf_DG_Granule": 2.8, "Hpf_Subiculum_Exc": 4.9,
    "Inh_Pvalb": 3.6, "Inh_Sst": 3.4, "Inh_Sst_Chodl": 3.5,
    "Inh_Vip": 3.1, "Inh_Lamp5_Sncg": 3.2,
    "Astro_Homeostatic": 1.6, "Astro_Reactive_Gfap": 2.1,
    "Microglia_Homeostatic": 0.75, "Microglia_DAM_Stage1": 0.95, "Microglia_DAM_Stage2": 1.15,
    "Oligo_Mature": 1.4, "OPC": 1.3,
    "Endothelial": 0.85, "VLMC_Pericyte": 0.90, "Lymphoid_T_B": 0.60,
}

# 3 morphological strata: [0] Neuronal, [1] Glial/Immune, [2] Vascular
STRATUM_MASK = np.zeros((3, len(CELL_TYPES)), dtype=np.float64)
STRATUM_MASK[0, :17] = 1.0
STRATUM_MASK[1, 17:24] = 1.0
STRATUM_MASK[1, 26] = 1.0
STRATUM_MASK[2, 24:26] = 1.0

# Fixed a-priori bleed scale applied to morphology-discordant edges (adj_bleed) by the
# classical heuristic M4. Chosen from hex-grid geometry (~2 of 6 neighbors cross a boundary).
HEURISTIC_BLEED_RATE = 0.38

LEARNED_MODEL_NAMES: dict[str, str] = {
    "none": "M6a_Learned_NoUnmix",
    "global": "M6b_Learned_GlobalKernel",
    "learned": "M6_Learned_MorphoKernel",
}


def build_stratum_mask(cell_types: list[str]) -> np.ndarray:
    """Builds a 3 x C morphological stratum mask [Neuronal, Glial/Immune, Vascular]
    for arbitrary cell-type lists (used for real datasets and missing-type stress tests)."""
    if cell_types == CELL_TYPES:
        return STRATUM_MASK.copy()
    mask = np.zeros((3, len(cell_types)), dtype=np.float64)
    for c, name in enumerate(cell_types):
        low = name.lower()
        if any(k in low for k in ("endo", "vlmc", "peri", "vasc", "smc", "fibro")):
            mask[2, c] = 1.0
        elif any(k in low for k in ("astro", "micro", "dam", "oligo", "opc", "macro", "lymph", "t_cell", "b_cell", "immune", "glia", "epend")):
            mask[1, c] = 1.0
        else:
            mask[0, c] = 1.0
    return mask


def area_normalized_count(
    n_27_5: np.ndarray, n_45: np.ndarray, weight: float = 0.25, floor: float = 0.5
) -> np.ndarray:
    """Scales 45 um diffusion counts to the 27.5 um spot footprint before blending."""
    scale = (27.5 / 45.0) ** 2
    return np.maximum((1.0 - weight) * n_27_5 + weight * (n_45 * scale), floor)


@dataclass
class SpatialSlide:
    """Observable spatial transcriptomics + H&E slide container.

    Biophysical stain fields (`porosity`, `hem_od`, `eosin_od`, `structure_tensor`)
    are strictly observable Beer-Lambert optical-density quantities from brightfield H&E.
    Fields below the ground-truth divider (`is_plaque`, `bleed_rate_true`,
    `mix_true`, `w_true`, `p_true`) are strictly reserved for simulation
    evaluation and the explicitly labeled `M4_Oracle_Mixing` reference.
    """

    slide_id: str
    genotype: str
    coords: np.ndarray
    counts: np.ndarray
    n_tilde: np.ndarray
    strata: np.ndarray
    plip_raw: np.ndarray
    regions: np.ndarray | None = None
    is_boundary: np.ndarray | None = None
    pig_score: np.ndarray | None = None
    plip_pca: np.ndarray | None = None
    adj_iso: object | None = None
    adj_gated: object | None = None
    adj_bleed: object | None = None
    he_feats: np.ndarray | None = None
    porosity: np.ndarray | None = None
    hem_od: np.ndarray | None = None
    eosin_od: np.ndarray | None = None
    structure_tensor: np.ndarray | None = None
    off_coords: np.ndarray | None = None
    off_counts: np.ndarray | None = None
    gene_names: list[str] | None = None
    barcodes: list[str] | None = None
    # ---- Simulator ground truth: evaluation / explicitly-labelled oracle ONLY ----
    is_plaque: np.ndarray | None = None
    bleed_rate_true: np.ndarray | None = None
    mix_true: np.ndarray | None = None
    w_true: np.ndarray | None = None
    p_true: np.ndarray | None = None
