"""One magnetic quantum, its counted population, and its surviving partner."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def rounded(value):
    return float(f"{value:.11g}")


def reduced_outputs(dephase):
    # A two-level test pointer is sufficient to audit the partial-trace identity.
    angle = 0.61
    conditional = np.array([[math.cos(angle), -math.sin(angle)],
                            [math.sin(angle), math.cos(angle)]])
    drive = np.zeros((8, 8))
    for partner in range(2):
        for magnon in range(2):
            i = 4 * partner + 2 * magnon
            drive[i:i+2, i:i+2] = conditional if magnon else np.eye(2)
    state = np.zeros(8, complex)
    state[0] = 1 / math.sqrt(2)
    state[6] = -1j / math.sqrt(2)
    rho = np.outer(state, state.conj())
    if dephase:
        rho = np.diag(np.diag(rho))
    joint = drive @ rho @ drive.T
    return np.trace(joint.reshape(2,2,2,2,2,2), axis1=1, axis2=4)


def compute(cfg):
    gs = cfg["bell_qubit_coupling_over_2pi_Hz"]
    t = cfg["bell_duration_s"]
    pop = math.sin(2 * math.pi * gs * t) ** 2
    fr = cfg["bell_root_fidelity"]
    ferr = cfg["bell_quoted_width"]
    f = cfg["mm_mode_Hz"]
    omega = 2 * math.pi * f
    g = 2 * math.pi * cfg["mm_g0_over_2pi_Hz"]
    n = 1 / math.expm1(cfg["planck_Js"] * f / (cfg["kB_J_K"] * cfg["model_temperature_K"]))
    beta = 2 * g / omega
    thermal_factor = 2 * n + 1
    dmax = math.sqrt(-math.expm1(-beta**2 / thermal_factor))
    success = cfg["model_target_discrimination_success"]
    need = -math.log1p(-(2 * success - 1)**2)
    loss = -math.expm1(-thermal_factor * beta**2 / 2)
    no_record = np.linalg.norm(reduced_outputs(True) - reduced_outputs(False))
    assert no_record < 1e-14 and abs(pop**2 + (1-pop)**2 - .5) < .005
    assert dmax < 1e-11 and loss < 1e-12
    result = {
        "bell_half_swap_ns_predicted": rounded(1e9 / (8 * gs)),
        "conditional_purity_at_23_ns": rounded(pop**2 + (1-pop)**2),
        "measured_root_fidelity_and_model_overlap": [fr, rounded(fr**2)],
        "overlap_at_ends_of_one_quoted_width": [rounded((fr-ferr)**2),rounded((fr+ferr)**2)],
        "negativity_lower_bound_at_central_and_lower_values": [rounded(fr**2-.5),rounded((fr-ferr)**2-.5)],
        "tomography_settings": math.prod(cfg["tomo_rotations_displacements_times"]),
        "mechanical_half_period_ns": rounded(5e8 / f),
        "conditional_coherent_displacement_magnitude": rounded(beta),
        "thermal_mean_occupation": rounded(n),
        "conditional_added_bare_energy_J": rounded(cfg["planck_Js"] * f * beta**2),
        "ideal_pair_coherence_fraction_lost_half_period": rounded(loss),
        "upper_bound_thermal_trace_distance_0_vs_1": rounded(dmax),
        "upper_bound_ground_state_trace_distance": rounded(math.sqrt(-math.expm1(-beta**2))),
        "minimum_independent_preparations_for_target_success": rounded(need * thermal_factor / beta**2),
        "duration_lower_bound_with_arbitrary_bounded_number_force_s": rounded(math.sqrt(need * thermal_factor) / g),
        "finite_pointer_bell_and_dephased_outputs_equal": bool(no_record < 1e-14),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((BASE/"inputs.json").read_text(encoding="utf-8")))
    if args.check:
        assert json.loads((BASE/"results.json").read_text(encoding="utf-8")) == result
        print("3904: partner, population, pointer precision passed")
    else:
        print(json.dumps(result, indent=2))
