"""Check heat statistics and original purification for two resonant five-state bodies."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def probabilities(upper, dims):
    return np.repeat([float((1-upper)/dims[0]), float(upper/dims[1])], dims)


def gate_rotation(cosine, levels):
    side = len(levels)
    gate = np.eye(side**2)
    sine = np.sqrt(max(0, 1 - cosine**2))
    for i in np.where(levels == 0)[0]:
        for j in np.where(levels == 1)[0]:
            pair = [i*side+j, j*side+i]
            gate[np.ix_(pair, pair)] = [[cosine, -sine], [sine, cosine]]
    return gate


def random_shell_unitary(energy, rng):
    gate = np.zeros((energy.size, energy.size), complex)
    for shell in np.unique(energy):
        positions = np.flatnonzero(energy == shell)
        size = positions.size
        sample = rng.normal(size=(size, size)) + 1j*rng.normal(size=(size, size))
        basis, _ = np.linalg.qr(sample)
        gate[np.ix_(positions, positions)] = basis
    return gate


def readouts(gate, cold, hot, levels):
    side = len(levels)
    np.testing.assert_allclose(gate.conj().T @ gate, np.eye(side**2), atol=1e-12)
    tensor = gate.reshape(side, side, side, side)
    # Output cold, output hot, input cold, input hot in a two-time bath-energy read.
    events = abs(tensor)**2 * cold[None,None,:,None] * hot[None,None,None,:]
    bath_loss = levels[None,:] - levels[:,None]
    heat = events.sum(axis=(0,2))
    histogram = np.array([heat[bath_loss == value].sum() for value in (-1,0,1)])
    pop_cold = events.sum(axis=(1,2,3))
    pop_hot = events.sum(axis=(0,2,3))
    # Contract input/output stationary-site and its dedicated, unperturbed partner.
    contraction = np.einsum("abac,a->bc", tensor, cold)
    fidelity = (abs(contraction)**2 @ hot).sum()
    return histogram, pop_cold, pop_hot, float(fidelity)


def run(spec):
    dims = spec["degeneracies"]
    v, w = map(Fraction, spec["cold_hot_block_populations"])
    u, z = 1-v, 1-w
    levels = np.repeat([0,1], dims)
    energy = (levels[:,None] + levels[None,:]).ravel()
    cold, hot = probabilities(v, dims), probabilities(w, dims)
    rows = []

    def hist_exact(x):
        down, up = v*z*x, u*w*x
        return [down, 1-down-up, up]

    def bound(c):
        return z*(u+v*c)**2 + w*(v+u*c)**2

    for c in map(Fraction, spec["rotation_cosines"]):
        x = 1-c*c
        hist, left, right, fidelity = readouts(gate_rotation(float(c), levels), cold, hot, levels)
        np.testing.assert_allclose(hist, list(map(float, hist_exact(x))), atol=1e-12)
        np.testing.assert_allclose(left, probabilities(v+(w-v)*x, dims))
        np.testing.assert_allclose(right, probabilities(w-(w-v)*x, dims))
        assert abs(fidelity - float(bound(c))) < 1e-12
        rows.append({"x": str(x), "net_heat_per_gap": str((w-v)*x),
                     "heat_minus_zero_plus": list(map(str,hist_exact(x))),
                     "maximum_old_purification_overlap": str(bound(c))})

    side = len(levels)
    swap = np.eye(side**2).reshape(side,side,side,side).swapaxes(0,1).reshape(side**2,side**2)
    hist, left, right, fidelity = readouts(swap, cold, hot, levels)
    np.testing.assert_allclose(hist, list(map(float, hist_exact(1))))
    np.testing.assert_allclose(left, hot)
    np.testing.assert_allclose(right, cold)
    replace_overlap = u*u*z/dims[0]**2 + v*v*w/dims[1]**2
    assert abs(fidelity - float(replace_overlap)) < 1e-12

    rng = np.random.default_rng(spec["seed_for_energy_shell_stress_test"])
    for _ in range(spec["random_energy_preserving_gates"]):
        gate = random_shell_unitary(energy, rng)
        hist, _, _, fidelity = readouts(gate, cold, hot, levels)
        net = hist[2]-hist[0]
        x = net/float(w-v)
        assert -1e-12 <= x <= 1+1e-12
        np.testing.assert_allclose(hist, list(map(float,hist_exact(x))), atol=1e-12)
        assert fidelity <= float(bound(np.sqrt(max(0,1-x))))+1e-12
    return {"matched_energy_shell_rotation": rows, "swap_overlap_at_full_heat": str(replace_overlap),
            "numerical_arbitrary_shell_gates_checked": spec["random_energy_preserving_gates"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    result = run(json.loads((here/"inputs.json").read_text(encoding="utf-8")))
    results = here/"results.json"
    if args.check:
        assert result == json.loads(results.read_text(encoding="utf-8"))
    else:
        results.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
