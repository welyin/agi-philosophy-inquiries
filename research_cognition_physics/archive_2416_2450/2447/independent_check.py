"""Momentum labels from a saturated BPCB ladder and an odd-exchange certificate."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


K_B_MEV = 0.08617333262
MU_B_MEV_T = 0.05788381806


def energy_crossings(energy, gap, leg, stride):
    ratio = (energy - gap) / leg - 1
    assert abs(ratio) < 1
    phase = math.acos(ratio) / (2 * math.pi)
    return sorted(1 + (turn + sign * phase) / stride
                  for turn in range(stride + 1) for sign in (-1, 1)
                  if 0 < (turn + sign * phase) / stride < 0.5)


def compute():
    q_indices = np.array([3, 4])
    weights = np.array([11, 9]) / 20
    odd = np.arange(1, 32, 2)
    cosines = np.cos(np.pi * odd[:, None] * q_indices / 32)
    scores = cosines @ weights
    gaps = scores[0] - scores
    limiting = 1 + np.argmin(gaps[1:])
    assert odd[limiting] == 19
    margin = gaps[limiting]
    assert margin > 0.34469
    q_width = 0.003
    response = np.exp(-2 * np.pi**2 * q_width**2 * odd**2)
    sharp_response_gaps = gaps * response
    worst = 1 + np.argmin(sharp_response_gaps[1:])
    assert np.all(sharp_response_gaps[1:] >= margin * response[-1] - 1e-14)
    # Mixed even+odd source, including an unknown common shift. Linear centroids
    # use matched symmetric resolution with calibrated constant intensity.
    step = np.arange(1, 32)
    signed_even = np.where(step % 2 == 0, np.sin(step) / 100, 0)
    true = np.where(step % 2 == 1, 1 / (1 + step) ** 2, signed_even)
    folded = true * np.exp(-2 * np.pi**2 * q_width**2 * step**2)

    def centroid(k):
        return 19.3 + folded @ np.cos(np.pi * k * step / 32)

    def antisymmetric(k):
        return (centroid(k) - centroid(32 - k)) / 2

    measured = scores[0] * antisymmetric(0) - sum(w * antisymmetric(k) for w, k in zip(weights, q_indices))
    independent = np.sum(sharp_response_gaps * true[::2])
    assert abs(measured - independent) < 1e-12
    sigma_e = 0.005  # proposed bounded calibration, not experimental uncertainty
    possible_error = (1 + scores[0]) * sigma_e
    gap = 2.17 * MU_B_MEV_T * (14.8 - 13.6)
    leg = 3.2 * K_B_MEV  # inputs from QD energy and ZB field fits
    roots = []
    for energy in (0.35, 0.55):
        ones = energy_crossings(energy, gap, leg, 1)
        threes = energy_crossings(energy, gap, leg, 3)
        assert len(ones) == 1 and len(threes) == 3
        roots.append({"meV": energy, "1_step_Qh_rlu": ones, "3_step_Qh_rlu": threes})
    # Compare cube of rounded papers' listed errors only as a scenario grid.
    # Monotone inverse-cos in the angle parameter makes extrema occur at corners.
    tolerance_roots = []
    for energy in (0.35, 0.55):
        corner = np.array([energy_crossings(energy, g * MU_B_MEV_T * (14.8 - bs),
                                             j * K_B_MEV, 3)
                           for g in (2.14, 2.20) for bs in (13.4, 13.8) for j in (3.1, 3.3)])
        tolerance_roots.append({"meV": energy, "3_step_first_crossing_range": [
            float(corner[:, 0].min()), float(corner[:, 0].max())]})
    def simplify(x):
        if isinstance(x, dict):
            return {k: simplify(v) for k, v in x.items()}
        if isinstance(x, list):
            return [simplify(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), 9)
        return x
    return simplify({
        "round": 2447, "source": "Thielemann et al., PRL 102, 107204 (2009)",
        "experimental_settings": {"sample": "deuterated BPCB", "field_axis": "b", "B_T": 14.8,
                                  "T_K_FM_scans": 0.05, "chosen_energies_meV": [0.35, 0.55],
                                  "QD_Jleg_K": [3.2, 0.1], "FM_Jleg_K": [3.3, 0.1], "QD_g_b": [2.17, 0.03],
                                  "zone_boundary_Bs_T": [13.6, 0.2], "FM_dispersion_Bs_T": [13.6, 0.1]},
        "continuous_crystal_design_not_published_centroids": {
            "low_field_leg_as_input_meV": leg, "relative_gap_meV": gap,
            "crossings": roots, "corner_scenarios_not_confidence_intervals": tolerance_roots},
        "64_rung_certificate": {
            "symmetric_bin_centers_Qh_rlu": [1 + k / 64 for k in (0, 32, 3, 29, 4, 28)],
            "pair_weights": weights.tolist(), "nearest_neighbor_score": scores[0],
            "clean_score_margin": margin, "limiting_odd_step": int(odd[limiting]),
            "gaussian_sigma_Qh_rlu_design": q_width, "sharp_margin_with_resolution":
            sharp_response_gaps[worst], "limiting_step_with_resolution": int(odd[worst]),
            "normalized_centroid_error_meV_design": sigma_e,
            "residual_error_bound_at_zero_reported_meV": possible_error,
            "positive_nonlocal_odd_exchange_bound_meV": possible_error / sharp_response_gaps[worst],
            "test_source_with_even_exchange_residual_meV": measured},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if check or path.exists():
        assert result == path.read_bytes()
    else:
        with path.open("xb") as stream:
            stream.write(result)
    print("2447 independent", hashlib.sha256(result).hexdigest()[:12])
