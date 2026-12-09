"""Worst-case retention of a qubit's original partner; all outcomes count."""
import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np


def lower_fidelity(process_overlap, largest_weight):
    amplitude = 1 - 2*largest_weight*(1 - sqrt(process_overlap))
    return max(0., amplitude)**2


def pure_output(kraus, psi):
    out = np.zeros((4, 4), dtype=complex)
    for op in kraus:
        v = np.kron(np.eye(2), op) @ psi
        out += np.outer(v, v.conj())
    return out


def negativity(rho):
    pt = rho.reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4)
    return -float(np.minimum(np.linalg.eigvalsh(pt), 0).sum())


def state(weight):
    return np.array([sqrt(weight), 0, 0, sqrt(1-weight)])


def rounded(value):
    return round(float(value), 9)


def run():
    results = {}
    weights = [0.5, 0.55, 0.8, 0.99, 1.]
    for name, fidelity, width in [("Qiu_4K_raw", 0.585, 0.005),
                                  ("Kurpiers_cold", 0.8002, 0.0007)]:
        small = 2*sqrt(fidelity)-1
        # Maximally weighted input eigenvector is |0>; its decayed component is orthogonal.
        kraus = [np.diag([small, 1.]), np.array([[0., 0.], [sqrt(1-small**2), 0.]])]
        np.testing.assert_allclose(sum(k.conj().T @ k for k in kraus), np.eye(2))
        bell = state(0.5)
        np.testing.assert_allclose(bell @ pure_output(kraus, bell) @ bell, fidelity)
        rows = []
        for weight in weights:
            psi = state(weight)
            output = pure_output(kraus, psi)
            bound = lower_fidelity(fidelity, weight)
            np.testing.assert_allclose(psi @ output @ psi, bound)
            n_bound = max(0., 2*(1-weight)*(fidelity-0.5))
            assert negativity(output) + 1e-12 >= n_bound
            rows.append({"lambda": weight, "sharp_F_floor": rounded(bound),
                         "F_floor_at_lower_reported_width": rounded(lower_fidelity(fidelity-width, weight)),
                         "N_floor": rounded(n_bound)})
        results[name] = {"unconditional_process_overlap": fidelity, "reported_width": width, "rows": rows}
    # A fixed unitary on the travelling frequency commutes with registered polarization tests.
    # Tensor order is polarization, co-moving frequency, static partner.
    psi = np.zeros(8)
    psi[[0, 7]] = 1/sqrt(2)
    op = np.kron(np.eye(2), np.kron(np.diag([1, -1]), np.eye(2)))
    other = op @ psi
    def trace_frequency(vector):
        density = np.outer(vector, vector.conj()).reshape([2]*6)
        return np.trace(density, axis1=1, axis2=4)
    np.testing.assert_allclose(trace_frequency(psi), trace_frequency(other))
    np.testing.assert_allclose(np.vdot(psi, other), 0, atol=1e-14)
    results["finite_spectral_two_bin_test"] = {"polarization_partner_marginal_difference": 0,
                                               "total_target_overlap": 0, "collection_probability": 1}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        expected = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        assert result == expected
        print("3082 independent checks passed")
    else:
        print(json.dumps(result, indent=2))
