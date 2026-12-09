"""Eight reversible routing-tag sectors, three labelled contacts, one physical spring."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIGNS = np.array(list(itertools.product((-1, 1), repeat=3)))


def evolve(p, cut, time=4.0):
    """The single-down-spin basis is closed under all three physical swaps."""
    g, h, detuning = p["g"], p["h"], p["detuning"]
    spring, mass = p["spring"], p["mass"]
    freq = math.sqrt((spring + p["anchor"]) / mass)
    up = np.sqrt(np.arange(1, cut))
    q = (np.diag(up, 1) + np.diag(up, -1)) / math.sqrt(2 * mass * freq)
    momentum = 1j * (np.diag(up, -1) - np.diag(up, 1)) * math.sqrt(mass * freq / 2)
    x = np.array([-0.5, 0.5] + [0.0] * 6) * p["endpoint_distance"]
    diagonal = (np.arange(cut) + 0.5) * freq + spring * x[:, None]**2 / 2
    routes = np.zeros((8, 32, 32))
    for sector, signs in enumerate(SIGNS):
        for arm in range(3):
            swapped = np.arange(4)
            swapped[[0, arm+1]] = swapped[[arm+1, 0]]
            for optical, parity in enumerate((1, -1)):
                base = 4 * (2 + 2 * arm + optical)
                for spin in range(4):
                    routes[sector, base+spin, base+spin] += detuning
                    routes[sector, base+spin, base+swapped[spin]] += parity * h
                    for end, factor in [(0, 1), (1, parity * signs[arm])]:
                        j = 4*end + spin
                        routes[sector, j, base+spin] = routes[sector, base+spin, j] = -g*factor/math.sqrt(2)

    spins = np.array([[0, 1, -1, 0], [-3, 1, 1, 1]], dtype=float)
    spins /= np.linalg.norm(spins, axis=1)[:, None]
    # Coordinates (tag sector, physical orbital, spin, oscillator, preparation).
    shape = (8, 8, 4, cut, 2)
    state = np.zeros(shape, complex)
    state[:, 0, :, 0, :] = spins.T/math.sqrt(2)
    state[:, 1, :, 0, :] = 1j * spins.T/math.sqrt(2)

    def operate(psi):
        internal = (routes @ psi.reshape(8, 32, cut*2)).reshape(shape)
        displacement = np.einsum("jl,vaslp->vasjp", q, psi)
        return (internal + diagonal[None, :, None, :, None] * psi
                - spring * x[None, :, None, None, None] * displacement)

    # Uniform matrix-exponential approximation with a spectral norm enclosure.
    norm_bound = (np.linalg.norm(routes, ord=np.inf, axis=(1, 2)).max()
                  + abs(diagonal).max() + spring*abs(x).max()*np.linalg.norm(q, ord=np.inf))
    steps = 24
    order = 28
    dt = time/steps
    z = dt*norm_bound
    one_error = math.exp(z)*z**(order+1)/math.factorial(order+1)
    error_bound = steps*one_error*math.exp(steps*one_error)
    assert error_bound < 2e-12
    for _ in range(steps):
        term = state
        new = state.copy()
        for n in range(1, order+1):
            term = (-1j*dt/n) * operate(term)
            new += term
        state = new
    density = np.abs(state)**2
    assert np.max(abs(density.sum(axis=(1, 2, 3)) - 1)) < 1e-12
    moments = np.einsum("vasjp,jl,vaslp->vp", state.conj(), momentum, state).real
    assert np.max(abs(moments + moments[::-1])) < 4e-12
    return moments, density[:, :, :, -1, :].sum(axis=(1, 2)).max(), error_bound


def calc():
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    fine, tail, error = evolve(inp, 16)
    coarse, _, _ = evolve(inp, 12)
    discrepancy = np.max(abs(fine - coarse))
    assert discrepancy < 2e-8
    rows = {}
    for j, label in enumerate(("K1_down_1_minus_2", "K_minus5_symmetric_outer")):
        values = fine[:, j]
        rows[label] = {
            "momentum_by_tags_in_lexical_order": values.tolist(),
            "momentum_without_tag_readout": float(values.mean()),
            "momentum_times_Z_each": (SIGNS.T @ values / 8).tolist(),
            "momentum_times_ZZZ": float(SIGNS.prod(axis=1) @ values / 8),
            "momentum_if_all_tags_plus": float(values[-1])}
    return {"time": 4, "probability_all_plus": 0.125, "orbitals": 8, "one_down_states": 4,
            "preparations": rows, "max_cut12_to16": float(discrepancy),
            "max_top_state_probability": float(tail), "time_series_norm_error_bound": float(error)}


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=8e-9, abs_tol=4e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calc()
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert close(result, json.loads(path.read_text(encoding="utf-8")))
        print("3541 independent routing markers OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
