"""Finite-temperature calorimetry and a separately calibrated source response."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path


def moment(lo, hi, order):
    """Integral of T^(2*order-1) dT, given the squared endpoints."""
    return F(hi**order - lo**order, 2 * order)


def output(value):
    return float(format(float(value), ".13g"))


def calculate():
    # Gibin et al., Table II, published coefficients with the table powers removed.
    # gamma is in J/(mol K^2), beta is in J/(mol K^4).
    beta, dbeta = F("8.29e-6"), F("0.04e-6")
    gamma, dgamma = F("6.5e-5"), F("0.2e-5")
    windows = [(17, 35), (49, 67), (81, 99)]
    moments = [[moment(*limits, order) for order in (1, 2, 3)] for limits in windows]
    linear = [row[0] * gamma for row in moments]
    lattice = [row[1] * beta for row in moments]
    heats = [a + b for a, b in zip(linear, lattice)]
    low, mid, high = heats
    assert (low + high) / 2 == mid
    assert (45 * low - 13 * high) / 32 == 9 * gamma
    assert (high - low) / 576 == beta
    residual = (moments[0][2] + moments[2][2]) / 2 - moments[1][2]
    assert residual == 9216
    ratios = [(9 * g + 810 * b) / (9 * g + 234 * b)
              for b in (beta - dbeta, beta + dbeta)
              for g in (gamma - dgamma, gamma + dgamma)]
    source_lattice_gain = low / lattice[0]
    source_lattice = [source_lattice_gain * value for value in lattice]
    gap = source_lattice[2] - high
    assert source_lattice[0] == low
    assert gap == F(32, 13) * linear[0] == F("0.00144")
    critical_error = (45 * low - 13 * high) / (45 * low + 13 * high)
    return {
        "sample": "Gibin et al., Table II, 98.68 atom-percent Si-30, 4-10 K fit",
        "windows_T_squared_K2": windows,
        "moments_K2_K4_K6": [[output(x) for x in row] for row in moments],
        "thermal_J_per_mol": {
            "linear": list(map(output, linear)),
            "cubic": list(map(output, lattice)),
            "total": list(map(output, heats)),
            "outer_ratio": output(high / low),
            "outer_ratio_shared_fit_rectangle": [output(min(ratios)), output(max(ratios))],
            "pure_cubic_outer_ratio": output(lattice[2] / lattice[0]),
            "epsilon_threshold_positive_linear_contrast": output(critical_error),
            "T5_outer_mean_minus_middle_K6": output(residual),
        },
        "hypothetical_source_equivalent_J_per_mol": {
            "equal_response": list(map(output, heats)),
            "only_cubic_gain_from_first_window": output(source_lattice_gain),
            "only_cubic": list(map(output, source_lattice)),
            "last_window_difference": output(gap),
            "difference_printed_gamma_rectangle": [
                output(gap * (gamma - dgamma) / gamma), output(gap * (gamma + dgamma) / gamma)
            ],
            "last_window_difference_over_c_squared_kg_per_mol": output(gap / 299792458**2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    content = json.dumps(calculate(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if path.read_text(encoding="utf-8") != content:
            raise SystemExit("independent_results.json differs from recomputation")
    else:
        path.write_bytes(content.encode("utf-8"))
    print(hashlib.sha256(content.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
