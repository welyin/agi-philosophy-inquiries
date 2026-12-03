"""Can coherent relations across two material shells escape all sector records?"""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SIGMA = np.diag([.25] * 2 + [.1] * 5)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-12)


def entropy(rho):
    spectrum = np.linalg.eigvalsh(rho)
    assert spectrum.min() >= -1e-12
    positive = spectrum[spectrum > 1e-13]
    return -np.dot(positive, np.log(positive))


def prepare(sign_bias):
    """Mix two orderings, then interfere them on ten disjoint equal-energy pairs."""
    swap = np.eye(49).reshape(7, 7, 49).transpose(1, 0, 2).reshape(49, 49)
    product = np.kron(SIGMA, SIGMA)
    incoming = product.copy()
    gate = np.eye(49, dtype=complex)
    for a in range(2):
        for b in range(2, 7):
            pair = [7*a + b, 7*b + a]
            incoming[pair[0], pair[0]] *= 1 + sign_bias
            incoming[pair[1], pair[1]] *= 1 - sign_bias
            gate[np.ix_(pair, pair)] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    energy = np.repeat([0, 1], [2, 5])
    total = (energy[:, None] + energy[None, :]).ravel()
    close(gate * total, total[:, None] * gate)
    close(gate.conj().T @ gate, np.eye(49))
    prepared = gate @ incoming @ gate.conj().T
    close(prepared.diagonal(), product.diagonal())
    return prepared, swap


def channel_with_bath(state, angle, contact, isometries):
    """Keep the actual two-level heat carrier through the conditional sector check."""
    distribution = np.array([5/7, 2/7])
    rho = np.kron(state, np.diag(distribution)).reshape(7, 14, 7, 14)
    after = np.zeros_like(rho, dtype=complex)
    for w in isometries:
        unitary = contact(w, angle)
        after += np.einsum("oi,aibj,pj->aobp", unitary, rho, unitary.conj(), optimize=True)
    after /= len(isometries)
    after = after.reshape(7, 7, 2, 7, 7, 2)
    reduced = np.trace(after, axis1=2, axis2=5).reshape(49, 49)
    outcomes = after.reshape(98, 98).diagonal().real.reshape(7, 7, 2)
    return reduced, outcomes


def native_swap_read(rho, swap, reader):
    eig, vectors = np.linalg.eigh(rho)
    purification = vectors * np.sqrt(np.maximum(eig, 0))
    # A mixed input with all bystanders retained; the probe acts only on the shell copies.
    norm, signal = reader(purification, swap @ purification)
    close(norm, 1)
    close(signal, np.trace(rho @ swap).real)
    return signal


def run():
    old = runpy.run_path(str(HERE.parent / "1823/check.py"))
    original_spin = runpy.run_path(str(old["HERE"] / old["INPUTS"]["previous_boundary_code"]))
    ports = [w for pair, w in old["embed_pairs"](original_spin).items() if 0 in pair]
    reader = runpy.run_path(str(HERE.parent / "1850/independent_check.py"))["x_reader"]()
    heat0, heat1 = runpy.run_path(str(HERE.parent / "1850/check.py"))["material_readout"]()
    rho, swap = prepare(.5)
    product = np.kron(SIGMA, SIGMA)
    rows = {}
    readouts = []
    for cosine in (.75, -.75):
        theta = math.acos(cosine)
        factor = (3 + 4 * cosine) / 7
        out, outcomes = channel_with_bath(rho, theta, old["contact"], ports)
        baseline, base_outcomes = channel_with_bath(product, theta, old["contact"], ports)
        close(baseline, product)
        close(outcomes, base_outcomes)
        close(out, product + factor * (rho - product))
        for axis in [0, 1]:
            marginal = np.trace(out.reshape(7, 7, 7, 7), axis1=axis, axis2=axis+2)
            close(marginal, SIGMA)
        z = .5 * factor
        information = ((1 + z) * math.log1p(z) + (1 - z) * math.log1p(-z)) / 4
        close(2 * entropy(SIGMA) - entropy(out), information)
        signal = native_swap_read(out, swap, reader)
        close(signal, .175 + z/2)
        probe_heat = heat0 + (heat1 - heat0) * (1 - signal) / 2
        readouts.append(outcomes)
        rows[str(cosine)] = {"sector_flip_rate": round((2/7) * math.sin(theta)**2, 10),
                             "coherence_retained": round(factor, 10), "joint_mutual_information_nats": round(information, 10),
                             "actual_probe_mean": round(signal, 10),
                             "old_heat_over_gap_on_probe": round(probe_heat, 10),
                             "joint_entropy_increase_nats": round(entropy(out) - entropy(rho), 10)}
    close(readouts[0], readouts[1])
    return {"initial_joint_mutual_information_nats": round(2 * entropy(SIGMA) - entropy(rho), 10),
            "old_local_exchange_heat_over_gap": 0, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    target = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(target.read_bytes())
        print("1854 independent PASS")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
