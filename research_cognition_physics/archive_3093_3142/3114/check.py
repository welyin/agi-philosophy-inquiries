"""Four local gauge layers with one spatial propagation port and a common clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I3 = np.eye(3)
I4 = np.eye(4)
PORT = np.diag([1., 0., 0., 0.])


def internal_laplacian(bonds):
    indices = np.arange(4)
    return sum(count * (I4 - I4[indices ^ shift])
               for shift, count in enumerate(bonds, 1))


def at_wavevector(wavevector):
    return 2 * np.sin(np.asarray(wavevector) / 2)


def compare_full_hamiltonian(lap, q, rate, nu):
    outer = np.outer(q, q)
    u = float(q @ q)
    stiffness = np.kron(lap, I3) + np.kron(PORT, u * I3 - outer)
    inverse_inertia = np.eye(12) + np.kron(np.linalg.pinv(lap) / nu, outer)
    m, axes = np.linalg.eigh(inverse_inertia)
    root = (axes * np.sqrt(m)) @ axes.T
    all_values = np.linalg.eigvalsh(rate * root @ stiffness @ root)
    transverse, vectors = np.linalg.eigh(lap + u * PORT)
    longitudinal = np.linalg.eigvalsh(lap)[1:] + u / nu
    physical = np.sort(np.r_[np.repeat(transverse, 2), longitudinal]) * rate
    assert abs(all_values[0]) < 1e-12
    np.testing.assert_allclose(all_values[1:], physical, atol=2e-13)
    return rate * transverse, rate * longitudinal, vectors[0, :] ** 2


def run(data):
    lap = internal_laplacian(data["internal_bonds"])
    rest, vectors = np.linalg.eigh(lap)
    rest[np.abs(rest) < 1e-12] = 0
    rate = data["spring"] / data["link_capacitance"]
    squared_gaps = rate * rest
    nu = data["temporal_multiplicity"]
    np.testing.assert_allclose(vectors[0] ** 2, np.full(4, .25))
    rest_polynomial = np.poly1d(np.poly(squared_gaps))
    derivative = np.polyder(rest_polynomial)
    cal_q = at_wavevector(data["calibration_k"])
    cal_u = cal_q @ cal_q
    cal_line = rate * np.linalg.eigvalsh(lap + cal_u * PORT)[0]
    inferred = 4 * rest_polynomial(cal_line) / (cal_u * derivative(cal_line))
    np.testing.assert_allclose(inferred, rate)
    gap = min(np.diff(rest))
    tests = []
    for k in data["test_k"]:
        q = at_wavevector(k)
        u = q @ q
        trans, long, port_weights = compare_full_hamiltonian(lap, q, rate, nu)
        predicted = np.sort(np.roots(rest_polynomial - inferred * u * derivative / 4))
        np.testing.assert_allclose(predicted, trans, atol=2e-11)
        np.testing.assert_allclose(squared_gaps[1:] + inferred * u / nu, long)
        assert 2 * u < gap
        bound = 3 * rate * u ** 2 / (16 * (gap - 2 * u))
        actual = np.max(np.abs(trans - squared_gaps - rate * u / 4))
        assert actual <= bound
        # Work per excitation when only the source-port magnetic stiffness changes.
        work = rate * u * port_weights / (2 * np.sqrt(trans))
        step = 1e-5
        frequencies = [np.sqrt(rate * np.linalg.eigvalsh(lap + u*np.exp(h)*PORT))
                       for h in (-step, step)]
        np.testing.assert_allclose((frequencies[1] - frequencies[0]) / (2 * step),
                                   work, atol=1e-9)
        tests.append({"k": k, "lattice_momentum_squared": u, "transverse_squared": trans.tolist(),
                      "longitudinal_squared": long.tolist(), "maximum_quadratic_error": actual,
                      "error_bound": bound, "magnetic_port_work_per_excitation": work.tolist()})
    alternative_nu = data["alternative_temporal_multiplicity"]
    q = at_wavevector(data["test_k"][0])
    _, alternative_long, _ = compare_full_hamiltonian(lap, q, rate, alternative_nu)
    deg_lap = internal_laplacian(data["degenerate_bonds"])
    eigs, axes = np.linalg.eigh(deg_lap)
    repeated = axes[:, np.isclose(eigs, 6.)]
    split = np.linalg.eigvalsh(repeated.T @ PORT @ repeated)
    np.testing.assert_allclose(split, [0, .5], atol=1e-14)
    return {"rest_squared_frequencies": squared_gaps.tolist(), "calibration_squared_line": cal_line,
            "one_line_inferred_rate": inferred, "low_momentum_squared_coefficient": rate / 4,
            "physical_polarizations_at_nonzero_k": 11, "held_out_wavevectors": tests,
            "alternative_longitudinal_squared_on_first_test": alternative_long.tolist(),
            "alternative_longitudinal_to_transverse_curvature_ratio": 4 / alternative_nu,
            "degenerate_normalized_first_order_splittings": [round(float(x), 12) for x in split]}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
