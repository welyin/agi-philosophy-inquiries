"""Internal transitions observed through the very supports that create binding."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
M = runpy.run_path(str(HERE / CONFIG["material_implementation"]))
OMEGA = M["OMEGA"]


def stationary_tables(route):
    seed, _ = M["prepare"](route)
    rows, energies = [], []
    for mask in range(8):
        swaps = [pair for i, pair in enumerate(M["CTRL"]) if mask >> i & 1]
        bits = M["OLD"]["swap"](seed, swaps)
        for pos in M["RAIL"]:
            charge, source, forces, energy = M["static"](bits, pos)
            assert sum(charge) == 0 and sum(source) == -4
            twin = M["static"](bits ^ M["MASK"], pos)
            assert np.array_equal(twin[2], forces) and twin[3] == energy
            rows.append(forces)
            energies.append(energy)
    forces, energy = np.array(rows), np.array(energies)
    sites, edges = len(charge), len(M["E"])
    assert (sites, edges) == (64, 128)
    uniform = np.column_stack((forces[:, :sites].sum(axis=1) / math.sqrt(sites),
                               forces[:, sites:].sum(axis=1) / math.sqrt(edges)))
    assert np.allclose(uniform, uniform[0])
    # In basis of the 192 displaced oscillator vacua attached to distinct matter states.
    squared = ((forces[:, None] - forces[None, :])**2).sum(axis=2)
    overlaps = np.exp(-squared / (4 * OMEGA))
    hopping = M["V"]
    block = np.diag(energy) + hopping * overlaps
    norm_hop = np.max(np.abs(hopping).sum(axis=1))
    bound = np.max((np.abs(hopping) * np.sqrt(-np.expm1(-squared / (2 * OMEGA)))).sum(axis=1))
    separation = OMEGA - np.ptp(energy) - 2 * norm_hop
    return block, forces, uniform[0], bound, separation


def evaluate(route):
    h, forces, uniform, b, separation = stationary_tables(route)
    left, right = CONFIG["probe_sites_in_fixed_order"]
    profile = (forces[:, left] - forces[:, right]) / math.sqrt(2)
    val, states = np.linalg.eigh(h)
    visibility = (states[[0, -1]]**2).sum(axis=0)
    i, j = sorted(np.argsort(-visibility)[:2].tolist())
    matrix = states.T @ (profile[:, None] * states)
    weights = matrix[:, i]**2
    assert np.isclose(sum(weights), (states[:, i]**2) @ profile**2, atol=1e-14)
    inelastic = sum(weights) - weights[i]
    split = val[j] - val[i]
    norm_f = max(abs(profile))
    delta = b**2 / separation

    def state_distance(index):
        # Block Q has all energies above max(PHP)+separation. Exact low eigenvalues
        # lie in [a_l-delta,a_l]; project a normalized low eigenstate off e_index.
        spacing = min(abs(np.delete(val, index) - val[index]))
        assert spacing > 2 * delta
        outside = math.hypot(b / separation, delta / (spacing - delta))
        assert outside < 1
        return outside * math.sqrt(2 / (1 + math.sqrt(1 - outside**2)))

    distance_i, distance_j = state_distance(i), state_distance(j)
    amp_error = norm_f * (distance_i + distance_j)
    amp = abs(matrix[j, i])
    gap_bounds = [split - delta, split + delta]
    weight_bounds = [max(0, amp - amp_error)**2, min(norm_f, amp + amp_error)**2]
    assert 0 < gap_bounds[0] < gap_bounds[1] < OMEGA
    displacement_bounds = [w / (1 - (g / OMEGA)**2)**2 for w, g in zip(weight_bounds, gap_bounds)]
    # F commutes with the vacuum-fiber projector. The low exact spectral projector
    # has equal rank 24; its largest principal sine is at most the HS norm of its
    # projection into the complementary oscillator sector.
    high_force_weight = (norm_f * (1 + math.sqrt(len(val))) * b / separation)**2
    variance_error = 6 * norm_f**2 * distance_i
    # Signed frequencies allow both stimulated emission and absorption from this prepared branch.
    return {
        "doublet_indices_zero_based": [i, j],
        "site_edge_uniform_projections": uniform.tolist(),
        "differential_force_endpoint_values": profile[[0, -1]].tolist(),
        "initial_final_endpoint_overlap_sum_per_eigenstate": visibility[[i, j]].tolist(),
        "projected_transition_gap_Jzz": split,
        "projected_line_force_squared": weights[j],
        "projected_all_inelastic_force_squared": inelastic,
        "projected_fraction_in_line": weights[j] / inelastic,
        "projected_static_mean_force": matrix[i, i],
        "projected_inelastic_above_below": [sum(weights[i+1:]), sum(weights[:i])],
        "all_projected_final_lines_from_prepared_i_including_elastic": [
            {"index": k, "signed_frequency": freq, "force_squared": weight}
            for k, (freq, weight) in enumerate(zip(val - val[i], weights))],
        "off_block_norm_upper_and_gap_lower": [b, separation],
        "all_low_eigenvalue_downshift_upper": delta,
        "initial_final_state_norm_distances_upper": [distance_i, distance_j],
        "full_oscillator_transition_gap_bounds": gap_bounds,
        "full_force_line_weight_bounds": weight_bounds,
        "full_force_inelastic_sum_including_high_levels_bounds": [
            max(0, inelastic - variance_error), min(norm_f**2, inelastic + variance_error)],
        "force_weight_to_levels_above_the_24_lowest_upper": high_force_weight,
        "full_displacement_line_weight_bounds": displacement_bounds
    }


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 11)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = {key: evaluate(M["INP"]["background_preparations"][key])
               for key in [CONFIG["calibration"], *CONFIG["holdouts"]]}
    first, second = (results[k] for k in ("one_step", "intact_two_dimers"))
    ratio = second["projected_transition_gap_Jzz"] / first["projected_transition_gap_Jzz"]
    first_lo, first_hi = first["full_oscillator_transition_gap_bounds"]
    second_lo, second_hi = second["full_oscillator_transition_gap_bounds"]
    assert second_lo > first_hi
    out = rounded({"round": 3220, "backgrounds": results,
                   "gap_ratio_heldout_over_calibration_projected": ratio,
                   "full_gap_ratio_bounds": [second_lo / first_hi, second_hi / first_lo]})
    path = HERE / "results.json"
    if args.check:
        assert out == json.loads(path.read_text(encoding="utf-8"))
        print("3220 full-oscillator response and 24-state records OK")
    else:
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
