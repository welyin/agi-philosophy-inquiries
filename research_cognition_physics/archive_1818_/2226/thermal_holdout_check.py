"""A second cryogenic pressure dataset, free-length sensitivity and an adiabatic control."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STIFFNESS = np.array([167.73, 65.02, 80.33])  # Swyt, 4.2 K, GPa
SLOPES = {"77_K": [4.25, 4.11, .80], "4p2_K": [4.19, 4.02, .80]}
BULK = (STIFFNESS[0] + 2 * STIFFNESS[1]) / 3


def log_debye_entropy_coefficient(pressure, derivatives, order):
    """The Debye coefficient per mole is proportional to V rho^(3/2) <sum C_a^(-3/2)>."""
    z, weights = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * math.pi / order
    z = z[:, None]
    radius = np.sqrt(1 - z*z)
    x, y = radius * np.cos(phi), radius * np.sin(phi)
    directions = np.stack((x, y, np.broadcast_to(z, x.shape)), axis=-1)
    c11, c12, c44 = STIFFNESS + pressure * np.array(derivatives)
    products = directions[..., :, None] * directions[..., None, :]
    diagonal = c44 + (c11 - c12 - 2 * c44) * directions**2
    matrix = (c12 + c44) * products + np.eye(3) * diagonal[..., :, None]
    eigenvalues = np.linalg.eigvalsh(matrix)
    assert np.min(eigenvalues) > 0
    integral = (weights[:, None, None] * eigenvalues**-1.5).sum() / (4 * order)
    return float(np.log(integral) + pressure / (2 * BULK))


def acoustic_gamma(derivatives, order, step):
    hi = log_debye_entropy_coefficient(step, derivatives, order)
    lo = log_debye_entropy_coefficient(-step, derivatives, order)
    return -BULK * (hi - lo) / (6 * step)


def calculate():
    acoustic = {}
    for label, slopes in SLOPES.items():
        coarse = acoustic_gamma(slopes, 20, .001)
        fine = acoustic_gamma(slopes, 40, .0005)
        assert abs(coarse - fine) < 1e-6
        acoustic[label] = round(fine, 7)
    assert abs(acoustic["4p2_K"] - acoustic["77_K"]) < .02

    beta, volume = 7.44e-6, 12.05e-6  # J/(mol K^4) and representative m^3/mol
    candidates = [.20, .42]
    scale = beta / (3 * BULK * 1e9 * volume)
    alpha = [g * scale * 8.15**3 * 1e9 for g in candidates]
    fractional_length = [g * scale * (10**4 - 7**4) / 4 for g in candidates]
    length_gap_pm = .0348286997 * (fractional_length[1] - fractional_length[0]) * 1e12
    impulse_heat = beta * (6.02**4 - 6.00**4) / 4
    blocked_pressures = [g * impulse_heat / volume for g in candidates]
    free_volume = [g * impulse_heat / (BULK*1e9) for g in candidates]

    strain, start = .001, 6.
    rises = [1000 * start * math.expm1(g*strain) for g in candidates]
    uncertain_log_per_read = 2e-5
    strain_error = 2e-5
    ranges = [[g*(strain-strain_error)-4*uncertain_log_per_read,
               g*(strain+strain_error)+4*uncertain_log_per_read] for g in candidates]
    assert ranges[1][0] > ranges[0][1]
    # Pressure-dependent multiplicative thermometer gains cancel in the four-reading ratio.
    gain_low, gain_high = 1.002, .997
    for gamma in candidates:
        observed = math.log((gain_high * start * math.exp(strain*gamma))/(gain_low * start))
        reference = math.log((gain_high * start)/(gain_low * start))
        assert abs(observed - reference - strain*gamma) < 1e-14
    return {
        "pressure_derivatives_and_acoustic_gamma": {"dimensionless_slopes": SLOPES,
                                                   "gamma": acoustic},
        "PTB_8p15_K_alpha_in_1e-9_per_K": {"model": [round(a, 6) for a in alpha],
                                            "reported_fit_and_standard_uncertainty": [0., 11.2],
                                            "difference_over_uncertainty": round((alpha[1]-alpha[0])/11.2, 6)},
        "candidate_length_separation_at_7_to_10_K_pm": round(length_gap_pm, 5),
        "one_mol_heat_pulse_6_to_6p02_K": {
            "energy_microjoule": round(impulse_heat*1e6, 6),
            "volume_clamped_pressure_increment_Pa": [round(p, 8) for p in blocked_pressures],
            "traction_free_volume_increment_picoliter": [round(v*1e15, 8) for v in free_volume],
        },
        "proposed_adiabatic_and_isothermal_compression": {
            "log_volume_compression": strain, "pressure_step_MPa_first_order": round(BULK*strain*1000, 5),
            "temperature_rise_mK": [round(t, 7) for t in rises],
            "four_read_log_error_per_read": uncertain_log_per_read, "log_strain_error": strain_error,
            "four_read_D_ranges": [[round(x, 8) for x in row] for row in ranges],
            "guaranteed_separation_in_log_ratio": round(ranges[1][0]-ranges[0][1], 8),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "thermal_holdout_results.json"
    data = (json.dumps(calculate(), indent=2, ensure_ascii=False) + "\n").encode()
    if args.check:
        assert path.read_bytes() == data, "stored thermal holdout differs"
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
