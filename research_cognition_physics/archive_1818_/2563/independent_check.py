"""Test alternative flavor edges and sharp limits of parity-separated rates."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path


def signed_assignments(edges):
    labels = "uctdsbeMT"  # M is muon, T is tau. Neutrinos here have no extra flavor tags.
    valid = []
    for bits in itertools.product((0, 1), repeat=9):
        side = dict(zip(labels, bits))  # 1 is the calibrated tau side.
        if not side["T"] or any(side[a] != side[b] for a, b in edges):
            continue
        up, down, leptons = (sum(side[x] for x in group) for group in ("uct", "dsb", "eMT"))
        if up == down == leptons:
            valid.append("".join(map(str, bits)))
    return valid


def right_fraction_interval(x, y):
    """x=|L-R|, y=|L+R| after separate hadronic and leptonic calibrations."""
    den = 2 * (x*x + y*y)
    return [(x-y)**2 / den, (x+y)**2 / den]


def parity_scan(x, y):
    fractions = []
    for k in range(257):
        relative = cmath.exp(1j * math.pi * k / 256)
        left = (y + x * relative) / 2
        right = (y - x * relative) / 2
        assert math.isclose(abs(left-right), x, abs_tol=1e-12)
        assert math.isclose(abs(left+right), y, abs_tol=1e-12)
        fractions.append(abs(right)**2 / (abs(left)**2 + abs(right)**2))
    bounds = right_fraction_interval(x, y)
    assert all(math.isclose(a, b, abs_tol=1e-12)
               for a, b in zip(bounds, (min(fractions), max(fractions))))
    return [round(v, 12) for v in bounds]


def compute():
    double = ("cd", "cs")
    star = signed_assignments(double + ("cb",))
    wrong = signed_assignments(double + ("ub",))
    known_light = signed_assignments(double + ("ud",))
    true_bridge = signed_assignments(double + ("ud", "ub"))
    example = "011110011"  # u-, c+, t+, d+, s+, b-, e-, mu+, tau+
    assert example in wrong and example not in star
    assert len(star) == len(true_bridge) == 1 and len(known_light) == 4
    # Verify that normalizing the row gives no handedness bound for coherent currents.
    y = [3/13, 4/13, 12/13]
    assert math.isclose(sum(a*a for a in y), 1)
    fractions = []
    for degree in (0, 15, 30, 45, 60, 75, 90):
        theta = math.radians(degree)
        phase = cmath.exp(1j * theta)
        left = [phase * math.cos(theta) * v for v in y]
        right = [-1j * phase * math.sin(theta) * v for v in y]
        assert max(abs(l+r-v) for l, r, v in zip(left, right, y)) < 1e-12
        assert all(abs(abs(l-r)-v) < 1e-12 for l, r, v in zip(left, right, y))
        left_norm = sum(abs(v)**2 for v in left)
        right_norm = sum(abs(v)**2 for v in right)
        assert math.isclose(left_norm + right_norm, 1)
        fractions.append(round(right_norm, 10))
    # Quadrature is not a confidence construction. Use a hypothetical calibrated
    # common lower bound for the rate and a separate upper bound on contamination.
    rate_lower, contaminant_upper = 0.64, 0.09
    min_w_rate = (math.sqrt(rate_lower) - math.sqrt(contaminant_upper))**2
    assert math.isclose(math.sqrt(min_w_rate) + math.sqrt(contaminant_upper),
                        math.sqrt(rate_lower))
    return {
        "belle_charged_B": {
            "common_initial_sample_BB_pairs": 772000000,
            "tau_branching_in_1e-4_stat_syst": [1.25, 0.28, 0.27],
            "tau_fitted_yield_stat": [222, 50],
            "tau_significance_including_systematics_sigma": 3.8,
            "neutral_pion_light_lepton_branching_in_1e-4_stat_syst": [0.80, 0.08, 0.04],
            "raw_central_ratio_not_parity_normalized": round(1.25 / 0.80, 8),
        },
        "assignments_tau_fixed_no_extra_anomaly_sector": {
            "cd_cs_cb": len(star), "cd_cs_ub": len(wrong),
            "cd_cs_ud": len(known_light), "cd_cs_ud_ub": len(true_bridge),
            "mixed_witness_order_uctdsb_e_mu_tau": example,
            "cd_cs_ub_all": wrong,
        },
        "synthetic_calibrated_right_fraction": {
            "x_1_y_1": parity_scan(1, 1), "x_0p8_y_1p2": parity_scan(0.8, 1.2),
            "three_edges_fixed_norm_varying_right_fraction": fractions,
        },
        "competing_amplitude_example_in_one_common_rate_unit": {
            "total_lower": rate_lower, "other_upper": contaminant_upper,
            "vector_rate_guaranteed_lower": round(min_w_rate, 10),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_bytes() != raw:
            raise SystemExit("2563 independent result mismatch")
    else:
        target.write_bytes(raw)
    print("2563 independent", hashlib.sha256(raw).hexdigest()[:12])
