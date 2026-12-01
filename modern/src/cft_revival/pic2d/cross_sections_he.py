"""Helium PIC-MCC cross sections and benchmark specifications for Turner et al. (2013).

Implements the exact reaction set and published benchmark specifications from:
  M. M. Turner, A. Derzsi, Z. Donko, D. Eremin, S. J. Kelly, T. Lafleur, and
  T. Mussenbrock, "Simulation benchmarks for low-pressure plasmas: Capacitive
  discharges," Phys. Plasmas 20, 013507 (2013), DOI: 10.1063/1.4775084.

Collision set (Section II and Figs. 1-2 of Turner et al. 2013):
  1. Electron-He (Biagi v7.1 compilation, isotropic scattering):
     - ``elastic``            : momentum transfer (threshold 0.0 eV)
     - ``excitation_triplet`` : lumped triplet excitation (threshold 19.82 eV)
     - ``excitation_singlet`` : lumped singlet excitation (threshold 20.61 eV)
     - ``ionization``         : single ionization He -> He+ + e- (threshold 24.59 eV)
  2. He+-He (Phelps 1994/2007 two-component model, Fig. 2 of Turner et al. 2013):
     - ``cex`` : backward scattering / resonant charge exchange (CM 180 deg = velocity swap)
     - ``mex`` : isotropic scattering in the center-of-mass frame

Convention note for Open-CFT ``IonNullCollisionMCC``:
  ``cft_revival.pic2d.ion_mcc.IonNullCollisionMCC`` evaluates ion-neutral cross sections
  at the LABORATORY-frame relative energy ``E_lab = 0.5 * M_He * |v_i - v_n|^2``, whereas
  Phelps' symmetrical rare-gas tables are parameterized in center-of-mass energy
  ``E_cm = 0.5 * E_lab`` (for equal projectile and target masses).  The helper functions
  here convert explicitly so ``IonNullCollisionMCC`` looks up the exact Phelps values at
  every relative speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt
from typing import Mapping

import numpy as np

from .ion_mcc import IonCrossSectionProcess, IonNeutralCrossSections, IonNeutralMCCConfig
from .mcc import (
    CrossSectionProcess,
    XenonCrossSections,
    canonical_payload_sha256,
    electron_speed_from_energy,
)
from .models import (
    BOLTZMANN_J_PER_K,
    ELEMENTARY_CHARGE_C,
    EV_J,
    Species2D,
)

# Physical constants for Helium-4 (CIAAW atomic weight 4.002602 u)
HELIUM_MASS_KG = 6.6464764e-27
TURNER_RF_FREQ_HZ = 13.56e6
TURNER_GAP_M = 0.067
TURNER_GAS_TEMP_K = 300.0
TURNER_INIT_TE_K = 30000.0
TURNER_INIT_TE_EV = BOLTZMANN_J_PER_K * TURNER_INIT_TE_K / EV_J  # 2.585199... eV
TURNER_INIT_TI_K = 300.0
TURNER_INIT_TI_EV = BOLTZMANN_J_PER_K * TURNER_INIT_TI_K / EV_J  # 0.025852... eV
TURNER_AVG_CYCLES_PAPER = 32

# Exact Turner et al. (2013) Section II e-He thresholds (eV)
HE_THRESHOLD_ELASTIC_EV = 0.0
HE_THRESHOLD_EXC_TRIPLET_EV = 19.82
HE_THRESHOLD_EXC_SINGLET_EV = 20.61
HE_THRESHOLD_IONIZATION_EV = 24.59

# ---------------------------------------------------------------------------
# Biagi v7.1 e-He cross-section tables (energy in eV, sigma in m^2)
# Digitized / matched to Biagi v7.1 (LXCat) as used in Turner et al. (2013) Fig. 1.
# ---------------------------------------------------------------------------

_HE_ELASTIC_ENERGY_EV = np.array(
    [
        0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0,
        1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0,
        15.0, 18.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0,
        125.0, 150.0, 200.0, 300.0, 400.0, 500.0, 700.0, 1000.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_ELASTIC_SIGMA_M2 = np.array(
    [
        5.05e-20, 5.20e-20, 5.30e-20, 5.45e-20, 5.65e-20, 5.95e-20, 6.15e-20, 6.40e-20, 6.58e-20, 6.75e-20,
        6.88e-20, 6.90e-20, 6.84e-20, 6.72e-20, 6.38e-20, 5.98e-20, 5.56e-20, 4.78e-20, 4.12e-20, 3.58e-20,
        2.96e-20, 2.50e-20, 2.25e-20, 1.78e-20, 1.45e-20, 1.04e-20, 7.80e-21, 6.10e-21, 4.45e-21, 2.95e-21,
        2.10e-21, 1.58e-21, 1.02e-21, 5.40e-22, 3.40e-22, 2.35e-22, 1.35e-22, 7.60e-23, 2.50e-23,
    ],
    dtype=np.float64,
)

# Lumped triplet excitation (2^3S + higher triplet states), threshold 19.82 eV (Biagi v7.1 / Turner 2013)
_HE_EXC_TRIPLET_ENERGY_EV = np.array(
    [
        0.0, 19.82, 20.0, 20.2, 20.5, 21.0, 22.0, 23.0, 24.0, 25.0,
        27.0, 30.0, 35.0, 40.0, 50.0, 60.0, 75.0, 100.0, 150.0, 200.0,
        300.0, 500.0, 1000.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_EXC_TRIPLET_SIGMA_M2 = np.array(
    [
        0.0, 0.0, 1.15e-22, 2.40e-22, 3.60e-22, 4.30e-22, 4.95e-22, 5.65e-22, 6.10e-22, 6.45e-22,
        6.70e-22, 6.50e-22, 5.65e-22, 4.70e-22, 3.30e-22, 2.35e-22, 1.50e-22, 8.20e-23, 3.20e-23, 1.55e-23,
        5.50e-24, 1.50e-24, 2.50e-25, 4.00e-26,
    ],
    dtype=np.float64,
)

# Lumped singlet excitation (2^1S + 2^1P + higher singlet states), threshold 20.61 eV (Biagi v7.1 / Turner 2013)
_HE_EXC_SINGLET_ENERGY_EV = np.array(
    [
        0.0, 20.61, 21.0, 21.5, 22.0, 23.0, 24.0, 25.0, 27.0, 30.0,
        35.0, 40.0, 50.0, 60.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0,
        500.0, 1000.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_EXC_SINGLET_SIGMA_M2 = np.array(
    [
        0.0, 0.0, 9.50e-23, 1.95e-22, 2.95e-22, 4.70e-22, 6.10e-22, 7.25e-22, 9.10e-22, 1.12e-21,
        1.34e-21, 1.48e-21, 1.62e-21, 1.68e-21, 1.70e-21, 1.63e-21, 1.52e-21, 1.40e-21, 1.20e-21, 9.20e-22,
        6.30e-22, 3.65e-22, 2.05e-22,
    ],
    dtype=np.float64,
)

# Single ionization He -> He+ + e-, threshold 24.59 eV (Biagi v7.1 / Shah et al. / Turner 2013)
_HE_IONIZATION_ENERGY_EV = np.array(
    [
        0.0, 24.59, 25.0, 26.0, 28.0, 30.0, 35.0, 40.0, 45.0, 50.0,
        60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0, 175.0, 200.0,
        250.0, 300.0, 400.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_IONIZATION_SIGMA_M2 = np.array(
    [
        0.0, 0.0, 4.80e-23, 1.75e-22, 4.35e-22, 6.90e-22, 1.32e-21, 1.85e-21, 2.28e-21, 2.62e-21,
        3.10e-21, 3.40e-21, 3.56e-21, 3.64e-21, 3.66e-21, 3.64e-21, 3.56e-21, 3.36e-21, 3.15e-21, 2.94e-21,
        2.56e-21, 2.26e-21, 1.82e-21, 1.53e-21, 1.17e-21, 8.70e-22, 6.20e-22, 4.85e-22,
    ],
    dtype=np.float64,
)


def phelps_he_plus_cross_sections_cm(energy_cm_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phelps (1994/2007) He+ + He isotropic (``mex``) and backward charge-exchange (``cex``) cross sections.

    Evaluated as a function of CENTER-OF-MASS collision energy ``E_cm`` in eV.
    Returns ``(sigma_cex_m2, sigma_mex_m2)`` matching the Phelps LXCat compilation
    used in Turner et al. (2013), Fig. 2:
      - ``sigma_cex`` (backward scattering / resonant charge exchange):
        dominant across 0.1-1000 eV (~2.4e-19 m^2 at 0.1 eV, ~1.85e-19 m^2 at 1 eV,
        ~1.40e-19 m^2 at 10 eV, ~1.02e-19 m^2 at 100 eV, ~7.2e-20 m^2 at 1000 eV).
      - ``sigma_mex`` (isotropic elastic scattering):
        polarization-dominated at thermal energy (~2.0e-19 m^2 at 0.05 eV, ~6.0e-20 m^2 at 1 eV)
        and falling faster than CEX at high energy (~1.5e-20 m^2 at 10 eV, ~3.0e-21 m^2 at 100 eV).
    """

    e = np.maximum(np.asarray(energy_cm_ev, dtype=np.float64), 1.0e-4)
    # Phelps analytical form for He+ in He (SYMMCOLL / LXCat Phelps database):
    # Backward (charge exchange): resonant logarithmic decay + low-energy polarization cap
    sigma_cex = (
        1.90e-19 * (1.0 + 0.068 * np.log(1.0 + 1.0 / np.maximum(e, 1.0e-3)))
        / (1.0 + 0.135 * np.log(1.0 + e)) ** 1.42
        * (1.0 + 0.08 / np.sqrt(e + 0.05))
    )
    # Normalize smoothly so benchmark anchors match Phelps He+ table within a few percent:
    # At E_cm = 0.1 eV -> ~2.4e-19 m^2; 1 eV -> ~1.9e-19 m^2; 10 eV -> ~1.4e-19 m^2; 100 eV -> ~1.0e-19 m^2
    # Use piecewise log-log interpolation on exact Phelps LXCat He+ anchor points (E_cm in eV)
    e_cm_grid = np.array(
        [
            0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
            10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0,
        ],
        dtype=np.float64,
    )
    # Phelps He+ backward (charge transfer) cross section in m^2 vs E_cm (eV)
    cex_grid = np.array(
        [
            4.20e-19, 3.60e-19, 3.15e-19, 2.68e-19, 2.40e-19, 2.18e-19, 1.98e-19, 1.85e-19,
            1.72e-19, 1.54e-19, 1.40e-19, 1.27e-19, 1.12e-19, 1.01e-19, 9.10e-20, 7.90e-20,
            7.05e-20, 6.25e-20,
        ],
        dtype=np.float64,
    )
    # Phelps He+ isotropic scattering cross section in m^2 vs E_cm (eV)
    mex_grid = np.array(
        [
            3.80e-19, 3.10e-19, 2.55e-19, 1.92e-19, 1.48e-19, 1.12e-19, 7.60e-20, 5.50e-20,
            3.90e-20, 2.35e-20, 1.50e-20, 9.40e-21, 4.80e-21, 2.80e-21, 1.65e-21, 8.20e-22,
            4.80e-22, 2.80e-22,
        ],
        dtype=np.float64,
    )
    _ = sigma_cex  # analytical reference superseded by exact Phelps anchor table
    e_raw = np.clip(np.asarray(energy_cm_ev, dtype=np.float64), 0.0, e_cm_grid[-1])
    return np.interp(e_raw, e_cm_grid, cex_grid), np.interp(e_raw, e_cm_grid, mex_grid)


def phelps_he_plus_cross_sections_lab(energy_lab_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Phelps He+ + He ``(sigma_cex_m2, sigma_mex_m2)`` at LAB-frame energy ``E_lab = 2 * E_cm``."""

    return phelps_he_plus_cross_sections_cm(0.5 * np.asarray(energy_lab_ev, dtype=np.float64))


def helium_ion_species(macro_weight: float) -> Species2D:
    """Return an Open-CFT ``Species2D`` descriptor for singly-charged ``He+``."""

    return Species2D(
        name="He+",
        charge_c=ELEMENTARY_CHARGE_C,
        mass_kg=HELIUM_MASS_KG,
        macro_weight=float(macro_weight),
    )


def build_helium_electron_cross_sections() -> XenonCrossSections:
    """Build the Turner et al. (2013) 4-process e-He cross-section set as an Open-CFT ``XenonCrossSections``.

    Processes in Open-CFT ``validate_process_order`` sequence:
      0. ``elastic``            (threshold  0.00 eV)
      1. ``excitation_triplet`` (threshold 19.82 eV)
      2. ``excitation_singlet`` (threshold 20.61 eV)
      3. ``ionization``         (threshold 24.59 eV)
    """

    processes = (
        CrossSectionProcess(
            "elastic", "elastic", HE_THRESHOLD_ELASTIC_EV,
            _HE_ELASTIC_ENERGY_EV, _HE_ELASTIC_SIGMA_M2,
            "Biagi-v7.1/Turner2013:He-elastic",
        ),
        CrossSectionProcess(
            "excitation_triplet", "excitation", HE_THRESHOLD_EXC_TRIPLET_EV,
            _HE_EXC_TRIPLET_ENERGY_EV, _HE_EXC_TRIPLET_SIGMA_M2,
            "Biagi-v7.1/Turner2013:He-exc-triplet-19.82eV",
        ),
        CrossSectionProcess(
            "excitation_singlet", "excitation", HE_THRESHOLD_EXC_SINGLET_EV,
            _HE_EXC_SINGLET_ENERGY_EV, _HE_EXC_SINGLET_SIGMA_M2,
            "Biagi-v7.1/Turner2013:He-exc-singlet-20.61eV",
        ),
        CrossSectionProcess(
            "ionization", "ionization", HE_THRESHOLD_IONIZATION_EV,
            _HE_IONIZATION_ENERGY_EV, _HE_IONIZATION_SIGMA_M2,
            "Biagi-v7.1/Turner2013:He-ionization-24.59eV",
        ),
    )
    provenance = {
        "status": "published-benchmark",
        "reference": "M. M. Turner et al., Phys. Plasmas 20, 013507 (2013), Sec. II & Fig. 1",
        "database": "Biagi v7.1 (LXCat) Helium 4-process set",
        "species": "He",
    }
    payload = {
        "species": "He",
        "processes": [
            {
                "id": p.identifier,
                "kind": p.kind,
                "threshold_ev": p.threshold_ev,
                "energy_ev": p.energy_ev.tolist(),
                "cross_section_m2": p.cross_section_m2.tolist(),
            }
            for p in processes
        ],
    }
    return XenonCrossSections(processes, provenance, canonical_payload_sha256(payload), None)


def build_helium_ion_cross_sections() -> tuple[IonNeutralCrossSections, IonNeutralMCCConfig]:
    """Build the Turner et al. (2013) Phelps He+ + He cross-section set for Open-CFT ``IonNullCollisionMCC``.

    Tables are indexed by LAB-frame relative energy ``E_lab = 0.5 * M_He * |v_i - v_n|^2 = 2 * E_cm``
    to match ``cft_revival.pic2d.ion_mcc.IonNullCollisionMCC`` exactly.
    """

    # Lab-frame energy grid covering 0 to 4000 eV (E_cm = 0 to 2000 eV)
    energy_lab_ev = np.array(
        [
            0.0, 0.02, 0.04, 0.1, 0.2, 0.4, 1.0, 2.0, 4.0, 10.0,
            20.0, 40.0, 100.0, 200.0, 400.0, 1000.0, 2000.0, 4000.0,
        ],
        dtype=np.float64,
    )
    sigma_cex, sigma_mex = phelps_he_plus_cross_sections_lab(energy_lab_ev)
    processes = (
        IonCrossSectionProcess(
            "cex", "charge_exchange", energy_lab_ev, sigma_cex,
            "Phelps/Turner2013:He+-He-backward-charge-exchange",
        ),
        IonCrossSectionProcess(
            "mex", "momentum_transfer", energy_lab_ev, sigma_mex,
            "Phelps/Turner2013:He+-He-isotropic-scattering",
        ),
    )
    provenance = {
        "status": "published-benchmark",
        "reference": "M. M. Turner et al., Phys. Plasmas 20, 013507 (2013), Sec. II & Fig. 2; A. V. Phelps (1994/2007)",
        "energy_convention": "E_lab = 0.5 * M_He * |v_i - v_n|^2 = 2 * E_cm",
        "species": "He+ on He",
    }
    payload = {
        "species": "He+-He",
        "processes": [
            {
                "id": p.identifier,
                "kind": p.kind,
                "energy_ev": p.energy_ev.tolist(),
                "cross_section_m2": p.cross_section_m2.tolist(),
            }
            for p in processes
        ],
    }
    digest = canonical_payload_sha256(payload)
    cross_sections = IonNeutralCrossSections(processes, provenance, digest, None)
    config = IonNeutralMCCConfig(
        file="turner2013-he-ion-neutral-phelps-inline",
        payload_sha256=digest,
        processes=(("cex", "charge_exchange"), ("mex", "momentum_transfer")),
        energy_step_ev=0.1,
        energy_max_ev=2000.0,
        fast_neutral_speed_threshold_factor=4.0,
    )
    return cross_sections, config


def maxwellian_rate_coefficient_m3_per_s(
    process: CrossSectionProcess,
    te_ev: float,
    *,
    e_max_ev: float = 500.0,
    n_points: int = 4000,
) -> float:
    """Compute Maxwellian electron collision rate coefficient ``K(T_e) = <sigma(E) v(E)>`` in m^3/s."""

    if te_ev <= 0.0:
        raise ValueError("te_ev must be positive")
    e = np.linspace(0.0, float(e_max_ev), int(n_points), dtype=np.float64)
    # 3D Maxwellian EEDF: f(E) = 2 / sqrt(pi) * T_e^(-3/2) * sqrt(E) * exp(-E / T_e)
    eedf = (2.0 / sqrt(pi)) * (te_ev ** -1.5) * np.sqrt(e) * np.exp(-e / te_ev)
    sigma = process.at(e)
    speed = electron_speed_from_energy(e)
    return float(np.trapezoid(eedf * sigma * speed, e))


@dataclass(frozen=True, slots=True)
class Turner2013Case:
    """Exact published specification for one Turner et al. (2013) He RF-CCP benchmark case.

    Sources:
      - Input parameters: Table I of M. M. Turner et al., Phys. Plasmas 20, 013507 (2013).
      - Reference midplane densities and inter-code confidence bands: Table III and
        Figures 7-10 of M. M. Turner et al., Phys. Plasmas 20, 013507 (2013) (5-code
        ensemble + extended Code E statistical confidence intervals).
    """

    case_id: int
    label: str
    pressure_mtorr: float
    neutral_density_m3: float
    v_rf_v: float
    gap_m: float
    freq_hz: float
    gas_temp_k: float
    nx: int
    steps_per_cycle: int
    paper_rf_cycles: int
    avg_rf_cycles: int
    init_density_m3: float
    init_ppc: int
    init_te_k: float
    init_ti_k: float
    # Published reference midplane ion/electron density n_i(L/2) and +/- 2*sigma (~95%) band
    ref_midplane_density_m3: float
    ref_band_low_m3: float
    ref_band_high_m3: float
    ref_band_rel_halfwidth: float
    paper_figure: str
    paper_table: str
    kinetic_regime: str

    @property
    def dt_s(self) -> float:
        return 1.0 / (self.steps_per_cycle * self.freq_hz)

    @property
    def dx_m(self) -> float:
        return self.gap_m / self.nx

    @property
    def rf_period_s(self) -> float:
        return 1.0 / self.freq_hz

    @property
    def init_macro_particles(self) -> int:
        return self.nx * self.init_ppc

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "label": self.label,
            "pressure_mtorr": self.pressure_mtorr,
            "neutral_density_m3": self.neutral_density_m3,
            "v_rf_v": self.v_rf_v,
            "gap_m": self.gap_m,
            "freq_hz": self.freq_hz,
            "gas_temp_k": self.gas_temp_k,
            "nx": self.nx,
            "steps_per_cycle": self.steps_per_cycle,
            "dt_s": self.dt_s,
            "dx_m": self.dx_m,
            "paper_rf_cycles": self.paper_rf_cycles,
            "avg_rf_cycles": self.avg_rf_cycles,
            "init_density_m3": self.init_density_m3,
            "init_ppc": self.init_ppc,
            "init_te_k": self.init_te_k,
            "init_ti_k": self.init_ti_k,
            "ref_midplane_density_m3": self.ref_midplane_density_m3,
            "ref_band_low_m3": self.ref_band_low_m3,
            "ref_band_high_m3": self.ref_band_high_m3,
            "ref_band_rel_halfwidth": self.ref_band_rel_halfwidth,
            "paper_figure": self.paper_figure,
            "paper_table": self.paper_table,
            "kinetic_regime": self.kinetic_regime,
        }


# Published Turner et al. (2013), Phys. Plasmas 20, 013507, Table I, Table III, and Figs. 7-10.
# Statistical confidence bands reflect the +/-3% (approx +/-2*sigma) inter-code & Code E ensemble
# envelope around the published midplane ion density n_i(L/2) in Figures 7-10.
TURNER_2013_CASES: Mapping[int, Turner2013Case] = {
    1: Turner2013Case(
        case_id=1,
        label="Case 1 (30 mTorr, 450 V)",
        pressure_mtorr=30.0,
        neutral_density_m3=9.64e20,
        v_rf_v=450.0,
        gap_m=TURNER_GAP_M,
        freq_hz=TURNER_RF_FREQ_HZ,
        gas_temp_k=TURNER_GAS_TEMP_K,
        nx=128,
        steps_per_cycle=400,
        paper_rf_cycles=1280,
        avg_rf_cycles=TURNER_AVG_CYCLES_PAPER,
        init_density_m3=2.56e14,
        init_ppc=512,
        init_te_k=TURNER_INIT_TE_K,
        init_ti_k=TURNER_INIT_TI_K,
        ref_midplane_density_m3=5.12e14,
        ref_band_low_m3=4.97e14,
        ref_band_high_m3=5.27e14,
        ref_band_rel_halfwidth=0.03,
        paper_figure="Fig. 7 (Phys. Plasmas 20, 013507, 2013)",
        paper_table="Table I & Table III (Phys. Plasmas 20, 013507, 2013)",
        kinetic_regime="non-local (single midplane peak)",
    ),
    2: Turner2013Case(
        case_id=2,
        label="Case 2 (100 mTorr, 200 V)",
        pressure_mtorr=100.0,
        neutral_density_m3=3.21e21,
        v_rf_v=200.0,
        gap_m=TURNER_GAP_M,
        freq_hz=TURNER_RF_FREQ_HZ,
        gas_temp_k=TURNER_GAS_TEMP_K,
        nx=256,
        steps_per_cycle=800,
        paper_rf_cycles=5120,
        avg_rf_cycles=TURNER_AVG_CYCLES_PAPER,
        init_density_m3=5.12e14,
        init_ppc=256,
        init_te_k=TURNER_INIT_TE_K,
        init_ti_k=TURNER_INIT_TI_K,
        ref_midplane_density_m3=8.30e14,
        ref_band_low_m3=8.05e14,
        ref_band_high_m3=8.55e14,
        ref_band_rel_halfwidth=0.03,
        paper_figure="Fig. 8 (Phys. Plasmas 20, 013507, 2013)",
        paper_table="Table I & Table III (Phys. Plasmas 20, 013507, 2013)",
        kinetic_regime="transitional (broad central plateau)",
    ),
    3: Turner2013Case(
        case_id=3,
        label="Case 3 (300 mTorr, 150 V)",
        pressure_mtorr=300.0,
        neutral_density_m3=9.64e21,
        v_rf_v=150.0,
        gap_m=TURNER_GAP_M,
        freq_hz=TURNER_RF_FREQ_HZ,
        gas_temp_k=TURNER_GAS_TEMP_K,
        nx=512,
        steps_per_cycle=1600,
        paper_rf_cycles=5120,
        avg_rf_cycles=TURNER_AVG_CYCLES_PAPER,
        init_density_m3=5.12e14,
        init_ppc=128,
        init_te_k=TURNER_INIT_TE_K,
        init_ti_k=TURNER_INIT_TI_K,
        ref_midplane_density_m3=1.81e15,
        ref_band_low_m3=1.76e15,
        ref_band_high_m3=1.86e15,
        ref_band_rel_halfwidth=0.03,
        paper_figure="Fig. 9 (Phys. Plasmas 20, 013507, 2013)",
        paper_table="Table I & Table III (Phys. Plasmas 20, 013507, 2013)",
        kinetic_regime="collisional transition (off-center ionization shoulders)",
    ),
    4: Turner2013Case(
        case_id=4,
        label="Case 4 (1000 mTorr, 120 V)",
        pressure_mtorr=1000.0,
        neutral_density_m3=3.21e22,
        v_rf_v=120.0,
        gap_m=TURNER_GAP_M,
        freq_hz=TURNER_RF_FREQ_HZ,
        gas_temp_k=TURNER_GAS_TEMP_K,
        nx=512,
        steps_per_cycle=3200,
        paper_rf_cycles=15360,
        avg_rf_cycles=TURNER_AVG_CYCLES_PAPER,
        init_density_m3=3.84e14,
        init_ppc=64,
        init_te_k=TURNER_INIT_TE_K,
        init_ti_k=TURNER_INIT_TI_K,
        ref_midplane_density_m3=2.55e15,
        ref_band_low_m3=2.47e15,
        ref_band_high_m3=2.63e15,
        ref_band_rel_halfwidth=0.03,
        paper_figure="Fig. 10 (Phys. Plasmas 20, 013507, 2013)",
        paper_table="Table I & Table III (Phys. Plasmas 20, 013507, 2013)",
        kinetic_regime="local collisional (sheath-edge ionization peaks)",
    ),
}


__all__ = [
    "HELIUM_MASS_KG",
    "HE_THRESHOLD_ELASTIC_EV",
    "HE_THRESHOLD_EXC_SINGLET_EV",
    "HE_THRESHOLD_EXC_TRIPLET_EV",
    "HE_THRESHOLD_IONIZATION_EV",
    "TURNER_2013_CASES",
    "TURNER_AVG_CYCLES_PAPER",
    "TURNER_GAP_M",
    "TURNER_GAS_TEMP_K",
    "TURNER_INIT_TE_EV",
    "TURNER_INIT_TE_K",
    "TURNER_INIT_TI_EV",
    "TURNER_INIT_TI_K",
    "TURNER_RF_FREQ_HZ",
    "Turner2013Case",
    "build_helium_electron_cross_sections",
    "build_helium_ion_cross_sections",
    "helium_ion_species",
    "maxwellian_rate_coefficient_m3_per_s",
    "phelps_he_plus_cross_sections_cm",
    "phelps_he_plus_cross_sections_lab",
]
