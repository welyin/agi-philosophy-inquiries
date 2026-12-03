"""Inspect the prepared flag, the conditional state and a same-material blind test."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spins():
    # Real-vector representation, in units of hbar.
    axes = np.eye(3)
    return np.array([1j * np.cross(axis, axes).T for axis in axes])


def kronecker_power(vectors, n):
    result = np.ones((len(vectors), 1), complex)
    for _ in range(n):
        result = (result[:, :, None] * vectors[:, None, :]).reshape(len(vectors), -1)
    return result


def emitted(gate, n, expected):
    pts, wt, z, phi = gate.sphere(n + 4)
    basis = gate.harmonics(n, z, phi)
    coeff = np.eye((n+1)**2)[:, :1]
    for _ in range(n):
        coeff = np.concatenate([
            (basis.T @ ((wt * pts[:, i])[:, None] * basis[:, :n*n])) @ coeff[:n*n]
            for i in range(3)], axis=1)
    top = coeff[n*n:]
    weight = np.linalg.norm(top)**2
    assert np.isclose(weight, expected)
    assert np.allclose(top @ top.T / weight, np.eye(2*n+1)/(2*n+1))
    conditional = top.T @ top / weight
    transverse = np.sqrt(1-z*z)
    theta_vec = np.column_stack((z*np.cos(phi), z*np.sin(phi), -transverse))
    phi_vec = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    magnetic = (theta_vec + 1j*phi_vec)/np.sqrt(2)
    assert np.allclose(np.einsum("bi,kij,bj->bk", magnetic.conj(), spins(), magnetic).real, pts)
    arrows = kronecker_power(magnetic, n)
    mixture = (arrows.T * wt) @ arrows.conj()
    assert np.allclose(conditional, mixture, atol=1e-11)
    return {"window":n, "blank_probability":round(weight, 10), "conditional_rank":2*n+1}


def two_spin_ports(priors):
    eye = np.eye(9)
    swap = eye.reshape(3,3,3,3).transpose(1,0,2,3).reshape(9,9)
    singlet = np.eye(3).reshape(9)/np.sqrt(3)
    sectors = [np.outer(singlet, singlet), (eye-swap)/2,
               (eye+swap)/2-np.outer(singlet, singlet)]
    state = sectors[2].reshape(3,3,3,3)/np.sqrt(5)
    same = state.reshape(9,9) @ state.reshape(9,9).T
    cross_vectors = state.transpose(0,2,1,3).reshape(9,9)
    cross = cross_vectors @ cross_vectors.T
    probabilities = [[float(np.trace(s @ rho)) for s in sectors] for rho in (same,cross)]
    assert np.allclose(probabilities, [[0,0,1], [5/9,5/12,1/36]])
    weighted = priors[0]*same-priors[1]*cross
    best = (1+np.abs(np.linalg.eigvalsh(weighted)).sum())/2
    assert np.isclose(best,71/72)
    return {"same_and_cross_sector_probabilities":np.round(probabilities,10).tolist(),
            "best_blind_accuracy_given_flag":round(best,10),
            "blind_accuracy_all_ready_random_on_failure":round((2/3)*best+1/6,10)}


def compute():
    config = json.loads((HERE/"inputs.json").read_bytes())
    spec = importlib.util.spec_from_file_location("finite_emitter", HERE/config["previous_gate"])
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    old = json.loads((HERE/config["previous_probabilities"]).read_bytes())
    weights = {row["window"]:row["blank_on_next_call_probability"] for row in old}
    return {"exact_gate_and_directed_mixture":[emitted(gate,n,weights[n]) for n in config["horizons"]],
            "four_spin_one":two_spin_ports(config["blind_equal_priors"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(), indent=2)+"\n").encode()
    out = HERE/"results.json"
    if args.check or out.exists():
        if out.read_bytes() != raw:
            raise ValueError("Frozen result changed")
    else:
        with out.open("xb") as stream:
            stream.write(raw)
    print("2379", hashlib.sha256(raw).hexdigest()[:12])
