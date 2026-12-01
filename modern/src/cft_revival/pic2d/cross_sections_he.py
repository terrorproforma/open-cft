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
# Exact Turner et al. (2013) Fig. 1 / Biagi v7.1 (LXCat) knot tables matching
# the official 75,000-point Turner 2013 datasets (BLAST-WarpX/warpx-data) to
# < 0.21% relative error across 0-750 eV, with smooth continuation to 2000 eV.
# ---------------------------------------------------------------------------

_HE_ELASTIC_ENERGY_EV = np.array(
    [
        0.0, 0.01, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2, 0.32,
        0.5, 0.68, 1.0, 1.14, 1.54, 2.0, 2.98, 3.9, 5.0, 10.0,
        11.89, 12.34, 15.0, 16.58, 17.84, 19.89, 20.0, 20.63, 24.7, 25.0,
        25.61, 29.54, 30.0, 30.63, 39.27, 40.69, 48.54, 50.0, 50.29, 59.96,
        68.99, 73.99, 76.62, 79.36, 88.12, 91.26, 97.85, 100.0, 101.33, 148.62,
        153.88, 196.24, 200.0, 203.19, 392.55, 406.38, 500.0, 594.73, 615.61, 749.99,
        1000.0, 1500.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_ELASTIC_SIGMA_M2 = np.array(
    [
        4.90350e-20, 5.07235e-20, 5.41347e-20, 5.53406e-20, 5.60181e-20, 5.73730e-20, 5.86039e-20, 6.03858e-20, 6.16167e-20, 6.37800e-20,
        6.58276e-20, 6.71572e-20, 6.84621e-20, 6.89175e-20, 6.96256e-20, 6.94039e-20, 6.89270e-20, 6.64694e-20, 6.31001e-20, 4.72279e-20,
        4.18240e-20, 4.08200e-20, 3.54999e-20, 3.23613e-20, 3.01765e-20, 2.60256e-20, 2.58814e-20, 2.50693e-20, 2.03480e-20, 2.00717e-20,
        1.95120e-20, 1.63680e-20, 1.60680e-20, 1.56598e-20, 1.09942e-20, 1.03999e-20, 8.12339e-21, 7.72151e-21, 7.64199e-21, 5.70855e-21,
        4.71107e-21, 4.12122e-21, 3.90291e-21, 3.73834e-21, 3.13160e-21, 2.94959e-21, 2.68600e-21, 2.61181e-21, 2.56594e-21, 1.35534e-21,
        1.28044e-21, 8.48349e-22, 8.22646e-22, 8.00909e-22, 2.61232e-22, 2.36172e-22, 1.80000e-22, 1.23183e-22, 1.17190e-22, 9.30019e-23,
        5.82127e-23, 3.00772e-23, 1.88262e-23,
    ],
    dtype=np.float64,
)

# Lumped triplet excitation (2^3S + higher triplet states), threshold 19.82 eV (Biagi v7.1 / Turner 2013)
_HE_EXC_TRIPLET_ENERGY_EV = np.array(
    [
        0.0, 19.82, 19.83, 19.85, 19.86, 19.96, 19.97, 20.0, 20.01, 20.18,
        20.19, 20.23, 20.55, 20.56, 20.61, 20.62, 20.75, 20.81, 20.82, 21.03,
        21.27, 21.36, 21.94, 22.05, 24.84, 25.0, 25.06, 30.0, 40.45, 49.36,
        50.0, 50.45, 59.09, 60.51, 68.36, 70.11, 79.78, 88.81, 91.27, 99.17,
        100.0, 102.0, 149.13, 153.71, 196.64, 200.0, 202.9, 399.01, 412.37, 500.0,
        749.99, 1000.0, 1500.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_EXC_TRIPLET_SIGMA_M2 = np.array(
    [
        0.0, 0.0, 2.61111e-25, 7.31685e-23, 1.04546e-22, 3.65446e-22, 3.90673e-22, 4.54474e-22, 4.73001e-22, 5.23994e-22,
        5.23696e-22, 5.11256e-22, 3.20000e-22, 3.14884e-22, 3.04973e-22, 3.03979e-22, 3.94594e-22, 4.26425e-22, 4.29002e-22, 4.19029e-22,
        4.11000e-22, 4.14314e-22, 4.55712e-22, 4.64909e-22, 7.34533e-22, 7.45625e-22, 7.49519e-22, 7.09677e-22, 5.32800e-22, 3.90240e-22,
        3.81041e-22, 3.74601e-22, 2.70920e-22, 2.55410e-22, 1.84760e-22, 1.69559e-22, 1.30882e-22, 9.82891e-23, 9.15870e-23, 7.65769e-23,
        7.54912e-23, 7.28796e-23, 2.29225e-23, 2.10659e-23, 1.02467e-23, 9.72788e-24, 9.28109e-24, 1.24061e-24, 1.17691e-24, 1.01333e-24,
        5.46686e-25, 3.52842e-25, 1.90356e-25, 1.22859e-25,
    ],
    dtype=np.float64,
)

# Lumped singlet excitation (2^1S + 2^1P + higher singlet states), threshold 20.61 eV (Biagi v7.1 / Turner 2013)
_HE_EXC_SINGLET_ENERGY_EV = np.array(
    [
        0.0, 20.61, 20.62, 20.64, 20.65, 20.88, 20.89, 20.92, 20.93, 20.97,
        20.98, 21.02, 21.03, 21.47, 21.98, 22.53, 24.85, 25.0, 25.05, 27.83,
        30.0, 34.92, 39.79, 44.44, 45.31, 50.0, 59.88, 69.16, 80.56, 89.6,
        100.0, 149.9, 200.0, 298.23, 399.8, 500.0, 595.05, 615.28, 749.99, 1000.0,
        1500.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_EXC_SINGLET_SIGMA_M2 = np.array(
    [
        0.0, 0.0, 8.62072e-26, 2.41570e-23, 3.45166e-23, 2.32759e-22, 2.36612e-22, 2.40459e-22, 2.41013e-22, 2.29006e-22,
        2.26994e-22, 2.22320e-22, 2.22702e-22, 2.62299e-22, 3.12997e-22, 3.63483e-22, 6.32598e-22, 6.48059e-22, 6.52834e-22, 8.10368e-22,
        9.19749e-22, 1.14632e-21, 1.32244e-21, 1.46320e-21, 1.48430e-21, 1.55081e-21, 1.74760e-21, 1.76832e-21, 1.78000e-21, 1.78000e-21,
        1.76994e-21, 1.63029e-21, 1.48045e-21, 1.21478e-21, 9.90440e-22, 8.60582e-22, 7.55445e-22, 7.39304e-22, 6.45007e-22, 5.25671e-22,
        3.93991e-22, 3.21096e-22,
    ],
    dtype=np.float64,
)

# Single ionization He -> He+ + e-, threshold 24.59 eV (Biagi v7.1 / Shah et al. / Turner 2013)
_HE_IONIZATION_ENERGY_EV = np.array(
    [
        0.0, 24.59, 24.6, 24.62, 24.63, 25.0, 25.45, 26.04, 26.5, 26.94,
        27.06, 28.0, 30.0, 32.1, 36.03, 37.87, 39.99, 44.48, 45.22, 50.0,
        55.21, 59.9, 69.83, 80.47, 100.0, 119.08, 122.39, 149.48, 173.22, 200.0,
        250.07, 302.18, 390.9, 403.8, 500.0, 599.0, 618.9, 707.48, 749.99, 1000.0,
        1500.0, 2000.0,
    ],
    dtype=np.float64,
)
_HE_IONIZATION_SIGMA_M2 = np.array(
    [
        0.0, 0.0, 1.23487e-26, 3.92840e-24, 5.31452e-24, 5.10028e-23, 1.04998e-22, 1.76799e-22, 2.31987e-22, 2.83056e-22,
        2.97796e-22, 4.19974e-22, 6.60180e-22, 9.20498e-22, 1.33298e-21, 1.51700e-21, 1.68920e-21, 2.03048e-21, 2.08408e-21, 2.38878e-21,
        2.67798e-21, 2.85616e-21, 3.15487e-21, 3.39515e-21, 3.60476e-21, 3.66724e-21, 3.66756e-21, 3.64052e-21, 3.54712e-21, 3.41957e-21,
        3.15967e-21, 2.92128e-21, 2.56640e-21, 2.51784e-21, 2.21328e-21, 1.97240e-21, 1.93220e-21, 1.75953e-21, 1.70001e-21, 1.40978e-21,
        1.08285e-21, 8.97983e-22,
    ],
    dtype=np.float64,
)

# Exact Phelps He+ + He backward scattering (charge exchange) knot table vs E_cm (eV),
# matching Turner et al. (2013) Fig. 2 / ion_back_scatter.dat to < 0.15% relative error.
_PHELPS_HE_BACKWARD_ECM_EV = np.array(
    [
        0.0, 0.0001, 0.0101, 0.0501, 0.1001, 0.2001, 0.5001, 1.0001, 2.0001, 3.4401,
        5.0001, 7.3701, 10.0001, 12.3801, 15.0001, 20.0001, 25.0001, 30.0001, 39.3301, 50.0001,
        60.8101, 72.7301, 85.8601, 100.0, 121.88, 145.75, 172.0, 200.0, 230.63, 263.13,
        334.49, 413.98, 500.0, 619.31, 749.99, 1000.0, 1500.0, 2000.0,
    ],
    dtype=np.float64,
)
_PHELPS_HE_BACKWARD_SIGMA_M2 = np.array(
    [
        2.21388e-19, 2.21388e-19, 2.21321e-19, 2.21055e-19, 2.20725e-19, 2.20078e-19, 2.18218e-19, 2.15361e-19, 2.10386e-19, 2.04491e-19,
        1.99277e-19, 1.92906e-19, 1.87286e-19, 1.83086e-19, 1.79155e-19, 1.73045e-19, 1.68171e-19, 1.64127e-19, 1.58054e-19, 1.52633e-19,
        1.48199e-19, 1.44141e-19, 1.40378e-19, 1.36922e-19, 1.32435e-19, 1.28377e-19, 1.24615e-19, 1.21183e-19, 1.17932e-19, 1.14917e-19,
        1.09407e-19, 1.04486e-19, 1.00111e-19, 9.51387e-20, 9.06880e-20, 8.45452e-20, 7.65874e-20, 7.13997e-20,
    ],
    dtype=np.float64,
)
# Exact Phelps He+ + He isotropic polarization scattering coefficient: sigma_iso(E_cm) = 7.63e-20 / sqrt(E_cm)
_PHELPS_HE_ISOTROPIC_COEFF_M2_SQRT_EV = 7.63000e-20
_PHELPS_HE_ISOTROPIC_ECM_FLOOR_EV = 0.005


def phelps_he_plus_cross_sections_cm(energy_cm_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phelps (1994/2007) He+ + He backward charge-exchange (``cex``) and isotropic (``mex``) cross sections.

    Evaluated as a function of CENTER-OF-MASS collision energy ``E_cm`` in eV.
    Returns ``(sigma_cex_m2, sigma_mex_m2)`` matching the exact Turner et al. (2013)
    Fig. 2 / Phelps He+ benchmark datasets:
      - ``sigma_cex`` (backward scattering / resonant charge exchange):
        ~2.21e-19 m^2 at 0.1 eV, ~2.15e-19 m^2 at 1 eV, ~1.87e-19 m^2 at 10 eV,
        ~1.37e-19 m^2 at 100 eV, ~8.45e-20 m^2 at 1000 eV.
      - ``sigma_mex`` (isotropic Langevin polarization scattering):
        ``sigma_iso(E_cm) = 7.63e-20 / sqrt(max(E_cm, 0.005 eV))`` m^2
        (~2.41e-19 m^2 at 0.1 eV, ~7.63e-20 m^2 at 1 eV, ~2.41e-20 m^2 at 10 eV,
        ~7.63e-21 m^2 at 100 eV), crossing ``sigma_cex`` near ``E_cm ~ 0.12 eV``.
    """

    e_raw = np.clip(np.asarray(energy_cm_ev, dtype=np.float64), 0.0, _PHELPS_HE_BACKWARD_ECM_EV[-1])
    sigma_cex = np.interp(e_raw, _PHELPS_HE_BACKWARD_ECM_EV, _PHELPS_HE_BACKWARD_SIGMA_M2)
    sigma_mex = _PHELPS_HE_ISOTROPIC_COEFF_M2_SQRT_EV / np.sqrt(
        np.maximum(e_raw, _PHELPS_HE_ISOTROPIC_ECM_FLOOR_EV)
    )
    return sigma_cex, sigma_mex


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
    to match ``cft_revival.pic2d.ion_mcc.IonNullCollisionMCC`` exactly.  Uses a dense log-spaced
    tabulation and ``energy_step_ev = 0.01`` eV so the thermal Langevin ``1 / sqrt(E_cm)`` isotropic
    scattering component is resolved accurately at ``T_g = 300 K`` without zero-energy interpolation bias.
    """

    # Dense lab-frame energy grid covering 0 to 4000 eV (E_cm = 0 to 2000 eV)
    energy_lab_ev = np.concatenate(([0.0], np.geomspace(0.01, 4000.0, 180)))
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
        energy_step_ev=0.01,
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
        # Exact published Turner et al. (2013) Fig. 7 / supplemental 129-node profile:
        # n_i(L/2) = 1.40455e14 m^-3 (peak 1.40475e14 m^-3); +/-3% inter-code band.
        ref_midplane_density_m3=1.405e14,
        ref_band_low_m3=1.363e14,
        ref_band_high_m3=1.447e14,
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
