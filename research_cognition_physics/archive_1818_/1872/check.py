"""Check the three-carrier return using the historical seed gate and material payment."""

import argparse
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(8)
J = np.array([[0., 1.], [-1., 0.]])


def require_equal(left, right):
    np.testing.assert_allclose(left, right, atol=3e-12, rtol=1e-12)


def kron3(factors):
    return np.kron(np.kron(factors[0], factors[1]), factors[2])


def motion(angles):
    return kron3([math.cos(a) * np.eye(2) + math.sin(a) * J for a in angles])


def sector_projectors():
    axes = [kron3([J if i == axis else np.eye(2) for i in range(3)]) for axis in range(3)]
    return {(b, c): (IDENTITY - b * axes[0] @ axes[1]) @
            (IDENTITY - c * axes[0] @ axes[2]) / 4
            for b in (1, -1) for c in (1, -1)}


def joined_columns(seed_path):
    sys.path.insert(0, str(seed_path.parent))
    try:
        module = runpy.run_path(str(seed_path))
    finally:
        sys.path.pop(0)
    seed = np.zeros((2, 4, 4, 2, 4))
    seed[0, :, 0, 0] = np.eye(4)
    two = module["scatter_write_unscatter"](seed)[0, :, 0].reshape(2, 2, 2, 2, 2)
    # F_AB on a,b; then F_AC on the *same* A and the new c. Two bit memories i,j.
    return np.einsum("xyiab,zwjxc->zywijabc", two, two).reshape(32, 8)


def verify():
    setup = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    material = json.loads((HERE / setup["material_calibration"]).read_text(encoding="utf-8"))
    gap = material["gap_KG"]
    costs = material["named_store"]
    theta = setup["phase_tick_in_radians"]
    rates = np.asarray(setup["rates_in_common_clock_units"])
    sectors = sector_projectors()
    same = sectors[1, 1]
    require_equal(sum(sectors.values()), IDENTITY)
    joined = joined_columns((HERE / setup["birth_port"]).resolve())
    require_equal(joined.T @ joined, IDENTITY)
    require_equal(joined @ joined.T, np.kron(same, np.eye(4)))
    for (b, c), projection in sectors.items():
        bit = 2 * int(b < 0) + int(c < 0)
        branch = joined.reshape(8, 4, 8)[:, bit, :]
        require_equal(branch.T @ branch, projection)

    # A real lossless three-path junction, with output branch zero monitored.
    uniform = np.ones(3) / math.sqrt(3)
    diff = np.eye(3)[0] - uniform
    mixer = np.eye(3) - 2 * np.outer(diff, diff) / (diff @ diff)
    routed = np.zeros((24, 24))
    for addr, sign in enumerate([1, -1, 1]):
        sl = slice(addr * 8, (addr + 1) * 8)
        routed[sl, sl] = sign * motion(addr * theta * rates)
    junction = np.kron(mixer, IDENTITY)
    whole = junction.T @ routed @ junction
    prep = np.vstack((IDENTITY, np.zeros((16, 8))))
    signal = prep @ prep.T
    require_equal(whole.T @ whole, np.eye(24))
    require_equal(prep.T @ whole @ prep, same)
    require_equal(whole.T @ signal @ whole @ prep, prep @ same)
    require_equal(whole.T @ (np.eye(24) - signal) @ whole @ prep, prep @ (IDENTITY - same))
    require_equal((IDENTITY - motion(theta * rates) - motion(5 * theta * rates)) / 3, same)

    # All old local spectra and all three local state reductions agree in these two histories.
    def marginal(rho, keep):
        abc = "abc"
        ket, bra = abc, list(abc)
        bra[keep] = "d"
        return np.einsum(f"{ket}{''.join(bra)}->{abc[keep]}d", rho.reshape((2,) * 6))

    for sector in sectors.values():
        require_equal(np.trace(sector), 2)
        require_equal(sector @ sector, sector)
        for i in range(3):
            require_equal(marginal(sector / 2, i), np.eye(2) / 2)
    weight = setup["test_mixture_aligned_fraction"]
    states = {"all_same": same / 2, "one_opposite": sectors[1, -1] / 2,
              "independent": IDENTITY / 8,
              "mixed": (weight * same + (1 - weight) * sectors[-1, 1]) / 2}
    readings = {}
    for name, rho in states.items():
        common = float(np.trace(same @ rho))
        two_paths = [(1 + np.trace(rho @ motion(rates * a))) / 2
                     for a in (theta, theta / 2)]
        require_equal(two_paths, [3 * (1 - common) / 4,
                                  0.5 + math.sqrt(3) * (1 - common) / 4])
        readings[name] = [round(float(x), 10) for x in (common, *two_paths)]

    eta = (2 * theta * 3 * setup["relative_rate_error_per_site"]
           + 2 * setup["operator_norm_error_per_path_mixer"]
           + setup["calibrated_extra_phase_error_per_path"])
    vals = {}
    for test_rates in (rates, np.array([1., 1.2, 0.7])):
        omega = np.sum(test_rates)
        signed = [test_rates @ [1, b, c] for b, c in sectors]
        require_equal(omega - max(map(abs, signed[1:])), 2 * min(test_rates))
        vals[",".join(f"{x:g}" for x in test_rates)] = [round(float(x), 9) for x in signed]
    def bell_overlap_after_publication(projections):
        base = np.eye(8).ravel() / math.sqrt(8)
        recovered = [np.kron(projector, IDENTITY) @ base for projector in projections]
        return round(float(sum((base @ branch) ** 2 for branch in recovered)), 10)

    return {
        "gap": gap, "ranks": [int(np.trace(p)) for p in sectors.values()],
        "signed_frequencies_in_test_units": vals, "memory_real_dimension_for_lossless_join": 4,
        "return_probabilities_same_three_path_then_two_paths_at_tick_and_halftick": readings,
        "delay_shortest_construction_hbar_per_material_energy_unit": round(2 * theta / gap, 10),
        "energy_stored_three_excited_cells": round(3 * gap, 12),
        "mean_44_sources_for_three_payments_with_storage": round(3 / costs["prob_paid_given_44"], 8),
        "mean_raw_sources_for_three_payments_with_storage": round(3 / costs["prob_paid_given_raw"], 8),
        "simultaneous_success_three_independent_44_sources": round(costs["prob_paid_given_44"] ** 3, 8),
        "full_interferometer_operator_error_upper": round(eta, 12),
        "mistag_on_either_sector_upper": round(eta ** 2, 12),
        "bell_overlap_after_binary_flag_leak_and_uncompute": bell_overlap_after_publication([same, IDENTITY - same]),
        "bell_overlap_after_two_individual_flag_leaks_and_uncompute": bell_overlap_after_publication(sectors.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = verify()
    output = HERE / "results.json"
    if args.check:
        if result != json.loads(output.read_text(encoding="utf-8")):
            raise SystemExit("Saved numerical report differs from recomputation")
        receipt = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12]
        print("1872 verified", receipt)
    else:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
