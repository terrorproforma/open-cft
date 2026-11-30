"""Axisymmetric (r,z) electrostatic PIC-MCC for the CFT discharge channel.

Development/screening fidelity level.  See ``modern/docs/workstreams/pic2d-*.md``
for the formulation, simplification list, and claim boundary.
"""

from .anomalous_2d_theta import (
    ECDIConfig,
    ECDIResult,
    ecdi_config_from_cft_field,
    run_ecdi_2d_theta,
    scan_ecdi_axial_profile,
)
from .diagnostics_r6 import (
    SelfMagneticDiagnostic,
    SputterMaterial,
    WallErosionDiagnostic,
    compute_plasma_beta_and_self_b,
    evaluate_wall_erosion_and_ion_see,
    evaluate_wall_erosion_and_ion_see_binned,
    ion_induced_see_yield,
    sputter_yield_atoms_per_ion,
)
from .models import (
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DError,
    PIC2DStabilityError,
    PIC2DValidationError,
    PoissonConfig2D,
    Species2D,
    StabilityLimits,
    StabilityReport2D,
    electron_species,
    require_stable,
    stability_report,
    xenon_ion_species,
)
from .neutrals import NeutralizerGasConfig
from .plume_raytrace import (
    FarFieldPlumeResult,
    trace_plume_binned,
    trace_plume_from_diagnostics,
    trace_plume_particles,
    trace_plume_rays,
)
from .xe2_physics import (
    Xe2IonizationResult,
    Xe2IonizationTally,
    Xe2PlusConfig,
    XenonDoubleIonCrossSections,
    apply_xe2_ionization_step,
    xe2_current_thrust_summary,
    xe2_thrust_factor,
    xenon_double_ion_species,
)

__version__ = "0.1.0"

__all__ = [
    "BoundaryPotentials",
    "ChannelGeometry",
    "DielectricWallConfig",
    "ECDIConfig",
    "ECDIResult",
    "FarFieldPlumeResult",
    "FieldSchemeConfig",
    "Grid2D",
    "NeutralizerGasConfig",
    "PIC2DConvergenceError",
    "PIC2DDeviceError",
    "PIC2DError",
    "PIC2DStabilityError",
    "PIC2DValidationError",
    "ParticleArrays",
    "PoissonConfig2D",
    "SelfMagneticDiagnostic",
    "Species2D",
    "SputterMaterial",
    "StabilityLimits",
    "StabilityReport2D",
    "WallErosionDiagnostic",
    "Xe2IonizationResult",
    "Xe2IonizationTally",
    "Xe2PlusConfig",
    "XenonDoubleIonCrossSections",
    "__version__",
    "apply_xe2_ionization_step",
    "compute_plasma_beta_and_self_b",
    "ecdi_config_from_cft_field",
    "electron_species",
    "evaluate_wall_erosion_and_ion_see",
    "evaluate_wall_erosion_and_ion_see_binned",
    "ion_induced_see_yield",
    "require_stable",
    "run_ecdi_2d_theta",
    "scan_ecdi_axial_profile",
    "sputter_yield_atoms_per_ion",
    "stability_report",
    "trace_plume_binned",
    "trace_plume_from_diagnostics",
    "trace_plume_particles",
    "trace_plume_rays",
    "xe2_current_thrust_summary",
    "xe2_thrust_factor",
    "xenon_double_ion_species",
    "xenon_ion_species",
]
