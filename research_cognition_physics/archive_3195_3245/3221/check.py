"""Two physical paths per exchange. All five paths can be open simultaneously."""
import argparse
import json
import math
from itertools import product
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
M = runpy.run_path(str(HERE / CFG["material_code"]))
GAP = CFG["bridge_gap_Jzz"]
ARM = CFG["single_arm_amplitude_Jzz"]
SCALE = 2 * ARM**2 / GAP
DIMS = (4, 4, 4, 7)
CONFIGS = list(product(*(range(n) for n in DIMS)))
INDEX = {state: i for i, state in enumerate(CONFIGS)}
ORIG = [INDEX[(mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, neutral)]
        for mask in range(8) for neutral in range(3)]


def diagonals(background):
    routes = M["INP"]["background_preparations"]
    seed, _ = M["prepare"](routes[background])
    cal, _ = M["prepare"](routes[CFG["calibration_background"]])
    fixture = M["static"](cal, M["RAIL"][0])[2]
    raw = []
    for state in CONFIGS:
        bits = seed
        for choice, (left, right) in zip(state[:3], M["CTRL"]):
            assert (seed >> left & 1, seed >> right & 1) == (1, 0)
            if choice:
                bits ^= 1 << left
            if choice == 1:
                bits ^= 1 << right
        slot = state[3]
        site = M["RAIL"][slot] if slot < 3 else CFG["mobile_rail_bridge_attachment"]
        q, _, force, _ = M["static"](bits, site)
        assert sum(q) == 0
        assert np.array_equal(force, M["static"](bits ^ M["MASK"], site)[2])
        auxiliary_count = sum(x >= 2 for x in state[:3]) + int(slot >= 3)
        raw.append(GAP * auxiliary_count + 0.5 * (q @ q + fixture @ fixture) - force @ fixture)
    return np.array(raw)


def path_operators(phi):
    h = np.zeros((len(CONFIGS), len(CONFIGS)))
    derivative = np.zeros_like(h)
    # For each link take symmetric/antisymmetric combinations of physical +,- bridge
    # orbitals; fixed phases render both matrices real. Two exits of all five links
    # share the same anchored phase. No phases from changing the momentum basis.
    edges = [(i, 0, 1, 2, 3) for i in range(3)] + [(3, 0, 1, 3, 4), (3, 1, 2, 5, 6)]
    low_maps = []
    for axis, left, right, even, odd in edges:
        low = np.zeros((24, 24))
        for row, config in enumerate(CONFIGS):
            choice = config[axis]
            if choice not in (left, right):
                continue
            if choice == left:
                couplings = [(even, 1, 0)]
            else:
                couplings = [(even, -math.cos(phi), math.sin(phi)),
                             (odd, -math.sin(phi), -math.cos(phi))]
            for target, amp, slope in couplings:
                dest = list(config)
                dest[axis] = target
                col = INDEX[tuple(dest)]
                h[row, col] = h[col, row] = math.sqrt(2) * ARM * amp
                derivative[row, col] = derivative[col, row] = math.sqrt(2) * ARM * slope
            if choice == left and row in ORIG:
                dest = list(config)
                dest[axis] = right
                i, j = ORIG.index(row), ORIG.index(INDEX[tuple(dest)])
                low[i, j] = low[j, i] = 1
        low_maps.append(low)
    return h, derivative, np.array(low_maps)


def run(back, phi):
    diagonal = diagonals(back)
    h, derivative, generators = path_operators(phi)
    h += np.diag(diagonal)
    energy, states = np.linalg.eigh(h)
    low = states[ORIG, :24]
    survival = (low**2).sum(axis=0)
    low = low / np.sqrt(survival)
    shifts = sum(x @ x for x in generators)
    model = np.diag(diagonal[ORIG]) - SCALE * shifts + SCALE * math.cos(phi) * sum(generators)
    approx_energy, approx_vec = np.linalg.eigh(model)
    # The opposite geometry has indistinguishable clamped spectra even with
    # several bridges occupied. Original ports are invariant under this map.
    signs = np.array([(-1)**(sum(v == 3 for v in s[:3]) + int(s[3] in (4, 6))) for s in CONFIGS])
    reflected, reflected_deriv, _ = path_operators(-phi)
    assert np.all(signs[ORIG] == 1)
    assert np.allclose(reflected + np.diag(diagonal), signs[:, None]*h*signs[None, :])
    assert np.allclose(reflected_deriv, -signs[:, None]*derivative*signs[None, :])
    # With all original links open, the energy derivatives provide an independent
    # finite-displacement check of the passive force on every chosen state.
    step = 1e-5
    neighbor_energies = []
    for sign in (-1, 1):
        neighbor_h, _, _ = path_operators(phi + sign * step)
        neighbor_energies.append(np.linalg.eigvalsh(neighbor_h + np.diag(diagonal))[:24])
    numerical_force = -(neighbor_energies[1]-neighbor_energies[0]) / (2 * step)
    forces = -np.sum(states[:, :24] * (derivative @ states[:, :24]), axis=0)
    assert np.max(abs(forces - numerical_force)) < 1e-7
    output = {}
    for n in CFG["sample_states_zero_based"]:
        active = np.array([SCALE * math.cos(phi) * low[:, n] @ op @ low[:, n] for op in generators])
        forecast = math.tan(phi) * np.sum(active)
        naive = np.linalg.eigvalsh(model + SCALE * shifts)[n]
        output[str(n)] = {"active_exchange_by_class_conditional": active.tolist(),
                          "passive_force_exact": forces[n],
                          "passive_force_from_five_active_means": forecast,
                          "passive_force_24_level_prediction_from_parameters_only":
                              SCALE*math.sin(phi)*approx_vec[:, n] @ sum(generators) @ approx_vec[:, n],
                          "bridge_present_probability": 1-survival[n],
                          "energy_exact": energy[n],
                          "energy_second_order": approx_energy[n],
                          "energy_if_diagonal_shift_suppressed": naive}
    return {"force_by_prepared_level": output,
            "smallest_no_aux_probability_over_24": min(survival),
            "gap_from_24th_to_25th": energy[24] - energy[23],
            "maximum_abs_energy_error_second_order_over_24": max(abs(np.linalg.eigvalsh(model) - energy[:24])),
            "maximum_abs_force_error_transferring_5_observed_terms_over_24":
                max(abs(forces - SCALE*math.sin(phi)*np.sum(low*(sum(generators)@low), axis=0)))}


def format_results(obj):
    if isinstance(obj, dict):
        return {k: format_results(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [format_results(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 8)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    bias = math.pi * CFG["phase_bias_over_pi"]
    assert np.isclose(SCALE*math.cos(bias), 0.08)
    phases = {"calibration": (CFG["calibration_background"], bias),
              "other_background": (CFG["heldout_background"], bias),
              "other_background_and_displacement": (CFG["heldout_background"], math.pi*CFG["heldout_phase_over_pi"])}
    background_delta = diagonals(CFG["heldout_background"]) - diagonals(CFG["calibration_background"])
    assert np.max(np.abs(background_delta - background_delta[0])) < 3e-13
    out = {"round": 3221, "dimension_physical_retained": [len(CONFIGS), len(ORIG)],
           "two_arm_coefficient_Jzz": SCALE, "constant_clamped_background_energy_shift": background_delta[0],
           "settings": {k: run(*v) for k,v in phases.items()}}
    results = format_results(out)
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == results
        print("3221 all five paths, 448-state forces and energy derivatives OK")
    else:
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
