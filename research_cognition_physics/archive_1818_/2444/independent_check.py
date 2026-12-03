"""BPCB strain/magnetization heat balance on an interacting finite ladder."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


RUNG_COUNT = 4
J_RUNG = 12.9
J_LEG = 3.6
PLANE_RESPONSE = np.array([[17.7, 6.6], [5.3, -7.1]])
HEAT_WEIGHTS = np.linalg.solve(PLANE_RESPONSE.T, np.array([J_RUNG, J_LEG]))


def bond_operator(words, bonds):
    indices = {word: index for index, word in enumerate(words)}
    matrix = np.zeros((len(words), len(words)))
    for column, word in enumerate(words):
        for left, right in bonds:
            different = ((word >> left) ^ (word >> right)) & 1
            matrix[column, column] += 0.25 - 0.5 * different
            if different:
                exchanged = word ^ (1 << left) ^ (1 << right)
                matrix[indices[exchanged], column] += 0.5
    return matrix


def calibrate_exchange_spectrum():
    rung_bonds = [(2 * i, 2 * i + 1) for i in range(RUNG_COUNT)]
    leg_bonds = [
        (2 * i + side, 2 * ((i + 1) % RUNG_COUNT) + side)
        for i in range(RUNG_COUNT) for side in (0, 1)
    ]
    rows = []
    for up in range(2 * RUNG_COUNT + 1):
        words = [w for w in range(1 << (2 * RUNG_COUNT)) if w.bit_count() == up]
        rung = bond_operator(words, rung_bonds)
        leg = bond_operator(words, leg_bonds)
        energy, vectors = np.linalg.eigh(J_RUNG * rung + J_LEG * leg)
        rung_mean = np.sum(vectors * (rung @ vectors), axis=0)
        leg_mean = np.sum(vectors * (leg @ vectors), axis=0)
        assert np.allclose(energy, J_RUNG * rung_mean + J_LEG * leg_mean)
        rows.extend(zip(energy, rung_mean, leg_mean, [up - RUNG_COUNT] * len(words)))
    return np.array(rows).T


def readout(spectrum, temperature, field):
    exchange, rung, leg, magnetization = spectrum
    energy = exchange - field * magnetization
    weights = np.exp(-(energy - min(energy)) / temperature)
    probabilities = weights / np.sum(weights)
    mean_e, mean_m = probabilities @ energy, probabilities @ magnetization
    operators = np.array([rung, leg, magnetization])
    means = operators @ probabilities
    temp_slopes = operators @ (probabilities * (energy - mean_e)) / temperature**2
    field_slopes = operators @ (probabilities * (magnetization - mean_m)) / temperature
    heat_capacity = probabilities @ (energy - mean_e) ** 2 / temperature**2
    return {
        "s": -np.sum(probabilities * np.log(probabilities)) / RUNG_COUNT,
        "m": mean_m / RUNG_COUNT,
        "w": PLANE_RESPONSE @ means[:2] / RUNG_COUNT,
        "c": heat_capacity / RUNG_COUNT,
        "w_T": PLANE_RESPONSE @ temp_slopes[:2] / RUNG_COUNT,
        "w_h": PLANE_RESPONSE @ field_slopes[:2] / RUNG_COUNT,
        "m_T": temp_slopes[2] / RUNG_COUNT,
        "m_h": field_slopes[2] / RUNG_COUNT,
    }


def compute_results():
    spectrum = calibrate_exchange_spectrum()
    temperature, low, high = 1.5, 17.0, 20.1
    start, stop, zero = [readout(spectrum, temperature, h) for h in (low, high, 0.0)]
    nodes, weights = np.polynomial.legendre.leggauss(32)
    integrated_m = (high - low) / 2 * sum(
        w * readout(spectrum, temperature, (high + low + (high - low) * x) / 2)["m"]
        for w, x in zip(weights, nodes)
    )
    exchange_change = HEAT_WEIGHTS @ (stop["w"] - start["w"])
    integrated_hdm = high * stop["m"] - low * start["m"] - integrated_m
    heat = temperature * (stop["s"] - start["s"])
    assert abs(exchange_change - integrated_hdm - heat) < 1e-10
    c_excess = HEAT_WEIGHTS @ (stop["w_T"] - zero["w_T"]) - high * stop["m_T"]
    maxwell = HEAT_WEIGHTS @ stop["w_h"] - high * stop["m_h"]
    assert abs(c_excess - (stop["c"] - zero["c"])) < 1e-10
    assert abs(maxwell - temperature * stop["m_T"]) < 1e-10
    dark_gap_ratio = 2.0
    dark_c = dark_gap_ratio**2 * math.exp(-dark_gap_ratio) / (1 + math.exp(-dark_gap_ratio))**2
    predicted_field = (J_RUNG + 2 * J_LEG) / (2.06 * 0.671713815)
    fields = {
        "source_parameters": {"J_rung_K": J_RUNG, "J_leg_K": J_LEG,
                              "g_a": 2.06, "mu_B_over_kB_K_per_T": 0.671713815,
                              "plane_matrix_1e5_e_per_bond_per_rung": PLANE_RESPONSE.tolist()},
        "calibrated_coefficients": {"plane_determinant": np.linalg.det(PLANE_RESPONSE),
                                    "K_per_scaled_area_acstar": HEAT_WEIGHTS[0],
                                    "K_per_scaled_area_bcstar": HEAT_WEIGHTS[1]},
        "separate_material_papers": {"predicted_upper_field_T_a_axis": predicted_field,
                                     "calorimetry_upper_field_T_a_axis": 14.4,
                                     "calorimetry_reported_uncertainty_T": 0.1,
                                     "central_difference_T_no_combined_error": predicted_field - 14.4},
        "periodic_interacting_ladder_design": {
            "rungs": RUNG_COUNT, "spin_basis_size": spectrum.shape[1],
            "temperature_K": temperature, "initial_h_K": low, "final_h_K": high,
            "delta_s_kB_per_rung": stop["s"] - start["s"],
            "area_only_exchange_change_K_per_rung": exchange_change,
            "integrated_h_dm_K_per_rung": integrated_hdm,
            "heat_from_two_area_and_m_K_per_rung": exchange_change - integrated_hdm,
            "temperature_times_delta_s_K_per_rung": heat,
            "full_c_final_in_kB_per_rung": stop["c"], "full_c_zero_field": zero["c"],
            "field_excess_c_from_field_subtracted_areas_and_M": c_excess,
            "field_slope_from_area_and_m": maxwell,
            "field_slope_from_T_times_dM_dT": temperature * stop["m_T"],
        },
        "unseen_singlet": {"gap_K": 1.0, "temperature_K": 0.5,
                           "added_c_kB_per_rung": dark_c, "added_field_excess_c": 0.0},
    }

    def clean(item):
        if isinstance(item, dict):
            return {key: clean(value) for key, value in item.items()}
        if isinstance(item, list):
            return [clean(value) for value in item]
        if isinstance(item, (float, np.floating)):
            return round(float(item), 9)
        return item

    return clean(fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(compute_results(), indent=2, ensure_ascii=False) + "\n").encode()
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2444 independent result mismatch")
    else:
        with path.open("xb") as file:
            file.write(data)
    print("2444 independent", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
