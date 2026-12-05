"""Finite-window charge work in two adjacent charge sectors. Energies in micro-eV."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def logz(energies, theta):
    return math.log(sum(math.exp(-e / theta) for e in energies))


def thermal_parts(temp, spectra, kb):
    return [-kb * temp * logz(levels, kb * temp) for levels in spectra]


def read_sweep(offset, half, theta):
    # Integral of the physical occupation from -half to +half.
    return theta * (np.logaddexp(0, (half - offset) / theta)
                    - np.logaddexp(0, (-half - offset) / theta))


def calc():
    params = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    source, cfg, const = params["source"], params["prospective"], params["constants"]
    tc, th = source["cold_K"], source["hot_K"]
    kb, magneton = const["k_microeV_per_K"], const["muB_microeV_per_T"]
    half = cfg["gate_sweep_halfwidth_microeV"]
    limit = cfg["max_midpoint_offset_microeV"]
    mu = [cfg["common_mu_cold_shift_for_test_microeV"], cfg["common_mu_hot_shift_for_test_microeV"]]
    # Independent 80-point Gauss-Legendre force integration, with no midpoint fit.
    nodes, weights = np.polynomial.legendre.leggauss(80)

    def sweeps(spectra, drifts=(0.0, 0.0)):
        free_spacing, work_spacing, quadratures = [], [], []
        for temp, reservoir, drift in zip((tc, th), mu, drifts):
            f0, f1, f2 = thermal_parts(temp, spectra, kb)
            a = [f1 - f0 - reservoir, f2 + drift - f1 - reservoir]
            assert max(map(abs, a)) <= limit
            theta = kb * temp
            works = [read_sweep(x, half, theta) for x in a]
            direct = [half * np.dot(weights, 1 / (1 + np.exp((half * nodes + x) / theta))) for x in a]
            assert max(abs(w - d) for w, d in zip(works, direct)) < 1e-10
            free_spacing.append(a[1] - a[0])
            work_spacing.append(works[0] - works[1])
            quadratures.append(list(direct))
        return {"spectra_microeV": spectra, "free_spacing_hot_minus_cold": free_spacing[1]-free_spacing[0],
                "work_combination_hot_minus_cold": work_spacing[1]-work_spacing[0],
                "gate_work_cold_then_hot_arms_1_2": quadratures}

    delta0 = source["zero_field_ST_excitation_microeV_approx"]
    zero = sweeps([[0.0], [0.0, 0.0], [0.0, delta0, delta0, delta0]])
    zeeman = source["g1_transport"] * magneton * source["crossing_transport_T"]

    def crossing(delta):
        # Relative to the actual, lower local energy at this field.
        return sweeps([[0.0], [0.0, zeeman], [0.0, abs(delta)]])

    base = kb * (th - tc) * math.log(2)
    lo, hi = 0.0, 100.0
    for _ in range(65):
        mid = (lo + hi) / 2
        if crossing(mid)["free_spacing_hot_minus_cold"] < -cfg["target_negative_fraction_of_ideal"] * base:
            lo = mid
        else:
            hi = mid
    edge = cfg["max_local_crossing_gap_microeV"]
    cap = sum(2 * kb * t * math.exp(-(half - limit)/(kb*t)) for t in (tc, th))
    tail = 3 * kb * (th + tc) * math.log1p(cfg["extra_partition_weight_relative_to_ground_per_sector"])
    error = cap + tail + cfg["max_double_difference_instrument_error_microeV"]
    drift = cfg["drift_counterexample_microeV"]
    false = sweeps([[0.0], [0.0, zeeman], [0.0, 0.0]], (0.0, drift))
    assert zero["free_spacing_hot_minus_cold"] - error > 0
    assert crossing(edge)["free_spacing_hot_minus_cold"] + error < 0
    assert false["free_spacing_hot_minus_cold"] > 0
    assert abs(crossing(hi)["free_spacing_hot_minus_cold"] + .5 * base) < 1e-11
    for record in (zero, crossing(0), crossing(edge), false):
        assert abs(record["free_spacing_hot_minus_cold"] - record["work_combination_hot_minus_cold"]) < cap
    return {"round": 2468, "energy_unit": "microeV", "ideal_ln2_one_arm_scale": base,
            "zero_field": zero, "crossing": crossing(0), "edge_of_crossing_acceptance": crossing(edge),
            "half_strength_gap_microeV": hi, "first_spin_gap_at_8p4T_microeV": zeeman,
            "readout_cap_bound": cap, "omitted_sector_bound": tail,
            "worst_total_error": error, "zero_certified_lower": zero["free_spacing_hot_minus_cold"]-error,
            "crossing_certified_upper": crossing(edge)["free_spacing_hot_minus_cold"]+error,
            "uncontrolled_temperature_dependent_second_sector_shift": false}


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return round(float(x), 10) if isinstance(x, (float, np.floating)) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(tidy(calc()), ensure_ascii=False, indent=2) + "\n"
    output = HERE / "results.json"
    if args.check:
        if output.read_text(encoding="utf8") != data:
            raise SystemExit("saved results differ")
    else:
        output.write_text(data, encoding="utf8")
    print("2468 OK", hashlib.sha256(data.encode()).hexdigest()[:12])
