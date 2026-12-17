"""Module III: Kinetically consistent hybrid Lagrangian-Eulerian RKHS 5-mode crowd field."""
from .rkhs_crowd_field import (
    DEFAULT_PASSAGE_WEIGHTS,
    DEFAULT_BURDEN_WEIGHTS,
    CorridorBox,
    OcclusionResidualROI,
    HybridRKHSCrowdField,
    FirstOrderGridFokkerPlanckPDE,
    ModeAgnosticSingleDensityField,
    gaussian_kernel_2d,
    rkhs_gaussian_box_integral,
    wasserstein_1d_empirical,
    sliced_wasserstein_2d,
)

__all__ = [
    "DEFAULT_PASSAGE_WEIGHTS",
    "DEFAULT_BURDEN_WEIGHTS",
    "CorridorBox",
    "OcclusionResidualROI",
    "HybridRKHSCrowdField",
    "FirstOrderGridFokkerPlanckPDE",
    "ModeAgnosticSingleDensityField",
    "gaussian_kernel_2d",
    "rkhs_gaussian_box_integral",
    "wasserstein_1d_empirical",
    "sliced_wasserstein_2d",
]
