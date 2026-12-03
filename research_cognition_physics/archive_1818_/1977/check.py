"""Compose the three actual births, two verified writing maps and all six boson outputs."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import comb, factorial, pi, sqrt
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT2 = sqrt(2)
D_A, D_B, H = (2, 0, 0), (0, 2, 0), (0, 0, 1)


def rn(value):
    return round(float(value), 12) or 0.0


def load_tree(config):
    api = runpy.run_path(str(HERE / config["birth_program"]))
    seed = json.loads((HERE / config["birth_configuration"]).read_bytes())["seed"]
    gate = api["birth_in_sign_basis"](seed)
    tree = np.kron(gate, gate).conj().T @ api["actual_carriers"](gate)
    np.testing.assert_allclose(tree, np.eye(4)[:, [1, 2]], atol=2e-13)
    writer = runpy.run_path(str(HERE / config["charge_and_light_program"]))["calculate"]()
    assert writer["whole_map_max_residual_rounded_12_places"] == 0
    assert writer["old_material_two_reference_signs_two_target_signs_two_stock_signs"] == 8
    return tree


def occupation_split(n, m):
    """Normalized Fock amplitudes for n and m photons in corresponding input rails."""
    for k in range(n + m + 1):
        q = sum(comb(n, i) * comb(m, k - i) * (-1)**(m - k + i)
                for i in range(max(0, k - m), min(k, n) + 1))
        coeff = sqrt(factorial(k) * factorial(n + m - k)
                     / (factorial(n) * factorial(m) * 2**(n + m)))
        if q:
            yield k, n + m - k, q * coeff


def propagate(tree, root, phase=0.0):
    logical = (tree @ root).reshape(2, 2)
    input_fock = defaultdict(complex)
    for j, k in product(range(2), repeat=2):
        first = {D_A: 0.5, D_B: 0.5, H: (-1)**j / ROOT2}
        second = {D_A: 0.5, D_B: 0.5, H: np.exp(1j * phase) * (-1)**k / ROOT2}
        for left, a in first.items():
            for right, b in second.items():
                input_fock[left, right] += logical[j, k] * a * b
    output = defaultdict(complex)
    for (left, right), amp in input_fock.items():
        if abs(amp) < 1e-14:
            continue
        for axes in product(*(occupation_split(n, m) for n, m in zip(left, right))):
            record = tuple(x[0] for x in axes) + tuple(x[1] for x in axes)
            output[record] += amp * axes[0][2] * axes[1][2] * axes[2][2]
    return {key: a for key, a in output.items() if abs(a) > 1e-14}


def bin_energy(output, units):
    bins = np.zeros(5)
    for occ, amp in output.items():
        n = sum(k * e for k, e in zip(occ[:3], units))
        m = sum(k * e for k, e in zip(occ[3:], units))
        assert n + m == 4
        bins[n] += abs(amp)**2
    np.testing.assert_allclose(sum(bins), 1, atol=2e-13)
    return bins


def calculate(config):
    tree = load_tree(config)
    units = config["photon_energies_in_epsilon"]
    roots = {"plus": np.array([1, 1]) / ROOT2, "minus": np.array([1, -1]) / ROOT2}
    states = {key: propagate(tree, root) for key, root in roots.items()}
    assert not (states["plus"].keys() & states["minus"].keys())
    assert {sum(k) for k in states["plus"]} == {2, 4}
    assert {sum(k) for k in states["minus"]} == {3}
    bins = {key: bin_energy(out, units) for key, out in states.items()}
    np.testing.assert_allclose(bins["plus"], [3/8, 0, 1/4, 0, 3/8], atol=2e-13)
    np.testing.assert_allclose(bins["minus"], [1/4, 0, 1/4, 1/2, 0], atol=2e-13)
    for root in ([1, 0], [0, 1], [1/ROOT2, 1j/ROOT2], [0.6, 0.8j]):
        pi_plus = abs(np.vdot(roots["plus"], root))**2
        fine = propagate(tree, root)
        for occ in states["plus"].keys() | states["minus"].keys():
            expected = pi_plus * abs(states["plus"].get(occ, 0))**2
            expected += (1-pi_plus) * abs(states["minus"].get(occ, 0))**2
            assert abs(abs(fine.get(occ, 0))**2 - expected) < 2e-13
    mu = config["receiver_rest_energy_in_epsilon"]
    shell = []
    for n in range(5):
        masses = [sqrt(mu**2 + 2*mu*k) for k in (n, 4-n)]
        kinetic = 2*mu + 4 - sum(masses)
        shell.append({"k_plus": n, "k_minus": 4-n,
                      "rest_energies_in_epsilon": list(map(rn, masses)),
                      "total_recoil_kinetic_in_epsilon": rn(kinetic)})
    summaries = {}
    k = np.arange(5)
    for key, hist in bins.items():
        product_moment = float(hist @ (k * (4-k)))
        assert abs(product_moment - (2.5 - 4*hist[4])) < 1e-13
        assert abs(hist[3] - (0.5 - 4*hist[4]/3)) < 1e-13
        assert abs(hist[0] - (0.25 + hist[4]/3)) < 1e-13
        summaries[key] = {"mean_k_plus": rn(hist @ k), "mean_k_minus": rn(hist @ (4-k)),
                          "impulse_product_in_epsilon_over_c_squared": rn(product_moment),
                          "mean_total_recoil_kinetic_in_epsilon": rn(sum(
                              p * s["total_recoil_kinetic_in_epsilon"] for p,s in zip(hist,shell)))}
    phase_tests = []
    for frac in config["relative_h_phase_tests_in_pi_units"]:
        phi = frac * pi
        opposite = bin_energy(propagate(tree, roots["minus"], phi), units)
        np.testing.assert_allclose(opposite[4], (1-np.cos(phi))/8, atol=2e-13)
        np.testing.assert_allclose(bin_energy(propagate(tree, roots["plus"], phi), units),
                                   bins["plus"], atol=2e-13)
        phase_tests.append({"phase_in_pi_units": rn(frac), "minus_histogram": list(map(rn, opposite))})
    return {"energy_histogram_given_ancestor_X": {k: list(map(rn,v)) for k,v in bins.items()},
            "full_fock_probabilities": {key: [{"A_B_h_at_plus_then_minus": list(occ),
                                               "probability": rn(abs(amp)**2)}
                                              for occ,amp in sorted(out.items())]
                                        for key,out in states.items()},
            "energy_shells_and_recoil": shell, "receiver_holdouts": summaries,
            "relative_second_transducer_h_phase": phase_tests,
            "number_parity_reads_ancestor_X_exactly": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_bytes()))
    body = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    target = HERE / "results.json"
    if args.check:
        if json.loads(target.read_bytes()) != result:
            raise SystemExit("Stored results differ")
    else:
        target.write_text(body, encoding="utf-8")
    print("1977 verified", sha256(body.encode()).hexdigest()[:12])
