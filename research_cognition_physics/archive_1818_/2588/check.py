"""Joint charge flags, localized spin and an untouched partner in a three-electron plaquette."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
STATES = [sum(1 << j for j in occ) for occ in itertools.combinations(range(8), 3)]
INDEX = {state: i for i, state in enumerate(STATES)}
SITES = ((0, 1), (1, 2), (2, 3), (3, 0))


def occupation(state, site):
    return ((state >> (2 * site)) & 3).bit_count()


def hamiltonian(onsite, release):
    h = np.zeros((len(STATES), len(STATES)))
    for column, state in enumerate(STATES):
        h[column, column] = onsite * sum(occupation(state, site) == 2 for site in range(4))
        for left, right in SITES:
            if not release and 0 in (left, right):
                continue
            for spin in (0, 1):
                a, b = 2 * left + spin, 2 * right + spin
                lo, hi = sorted((a, b))
                if ((state >> a) ^ (state >> b)) & 1:
                    middle = state & ((1 << hi) - (1 << (lo + 1)))
                    swapped = state ^ (1 << a) ^ (1 << b)
                    h[INDEX[swapped], column] = -((-1) ** middle.bit_count())
    assert np.array_equal(h, h.T)
    return h


def prepare():
    # Columns are the spin qubit at site 2. The common pair is a singlet on 1 and 3.
    initial = np.zeros((len(STATES), 2))
    for source_spin, first_spin in itertools.product((0, 1), repeat=2):
        state = (1 << (2 + first_spin)) | (1 << (4 + source_spin)) | (1 << (7 - first_spin))
        initial[INDEX[state], source_spin] = (-1) ** first_spin / np.sqrt(2)
    assert np.allclose(initial.T @ initial, np.eye(2))
    return initial


def branch_channel(evolved, require_hole):
    # All site-0 operators are number preserving. The site-0 orbitals come first in Fock order.
    environments = sorted({state >> 2 for state in STATES if occupation(state, 0) == 1
                           and (not require_hole or occupation(state, 2) == 0)})
    choi = np.zeros((4, 4), dtype=complex)
    kraus_residual = 0.0
    for env in environments:
        k = np.stack([evolved[INDEX[(env << 2) | (1 << spin)]] for spin in (0, 1)])
        vector = k.reshape(4)
        choi += np.outer(vector, vector.conj()) / 2
        kraus_residual = max(kraus_residual, np.linalg.norm(k - np.trace(k) * np.eye(2) / 2))
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    p = np.trace(choi).real
    joint_bell = (bell @ choi @ bell).real
    if require_hole:
        assert kraus_residual < 1e-10
        assert np.linalg.norm(choi - p * np.outer(bell, bell)) < 1e-10
    return {"probability": p, "joint_bell_probability": joint_bell,
            "conditional_bell_fidelity": joint_bell / p if p > 1e-12 else None}


def run_case(u, tau, release):
    e, basis = np.linalg.eigh(hamiltonian(u, release))
    evolved = basis @ (np.exp(-1j * tau * e)[:, None] * (basis.T @ prepare()))
    selected = [index for index, state in enumerate(STATES) if occupation(state, 2) == 0]
    hole = np.linalg.norm(evolved[selected]) ** 2 / 2
    joint = branch_channel(evolved, True)
    local = branch_channel(evolved, False)
    return {"onsite": u, "time": tau, "release": release, "hole_at_2": hole,
            "hole_at_2_without_single_at_0": hole - joint["probability"],
            "single_at_0_only": local, "joint_charge_flags": joint}


def run():
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    u, tau = inputs["onsite_in_hopping_units"], inputs["elapsed_hopping_units"]
    release, hold = (run_case(u, tau, switch) for switch in (True, False))
    full = run_case(0, np.pi / 2, True)
    assert abs(full["joint_charge_flags"]["probability"] - 1) < 1e-12
    assert hold["hole_at_2"] > .01 and hold["joint_charge_flags"]["probability"] < 1e-24
    assert release["hole_at_2_without_single_at_0"] > .001
    assert release["single_at_0_only"]["conditional_bell_fidelity"] < .95
    cases = [run_case(u0, t0, True) for u0, t0 in ((.5, .48), (3, 1.5), (20, 1.7), (80, 2))]
    thermal = inputs["hot_occupation"] * (1 - inputs["cold_occupation"])
    joint = release["joint_charge_flags"]["probability"]
    return {"dimension":len(STATES), "release": release, "hold": hold,
            "independent_exact_exchange_point": full, "other_same_symmetry_holds": cases,
            "all_start_positive_heat_and_receiver_bell": {
                "singlet_prepared": thermal * joint,
                "uncorrelated_unpolarized_pair": thermal * inputs["initial_singlet_weight_for_blind_thermal_run"] * joint}}


def stable(value):
    if isinstance(value, dict):
        return {key: stable(v) for key, v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return 0.0 if abs(value) < 1e-12 else float(f"{value:.9g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = stable(run())
    target = ROOT / "results.json"
    body = json.dumps(result, indent=2) + "\n"
    if parser.parse_args().check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("Saved result differs from the finite-sector calculation.")
    else:
        target.write_text(body, encoding="utf-8")
    print("2588", hashlib.sha256(body.encode()).hexdigest()[:12])
