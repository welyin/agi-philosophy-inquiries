"""Direct rotation average of two physical triples in Sym^3(R^3)."""
import argparse
from itertools import product
from math import factorial
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def triples(v):
    indices = [p for p in product(range(4), repeat=3) if sum(p) == 3]
    return np.stack([np.sqrt(6/np.prod([factorial(k) for k in p])) *
                     np.prod(v**np.array(p), axis=-1) for p in indices], axis=-1)


def rot(axis, angle):
    s, c = np.sin(angle), np.cos(angle)
    if axis == "z":
        return np.array([[c,-s,0], [s,c,0], [0,0,1]])
    return np.array([[c,0,s], [0,1,0], [-s,0,c]])


def calculate():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    g = (1+np.sqrt(5))/2
    axes = np.array([[0,1,g],[0,1,-g],[1,g,0],[1,-g,0],[g,0,1],[-g,0,1]]) / np.sqrt(1+g*g)
    moments = [float(np.mean((axes @ axes.T)**k)) for k in (2,4,6)]
    assert np.allclose(moments, [1/3,1/5,13/75])
    phase_count = inputs["haar_quadrature"]["euler_phases"]
    polar, w = np.polynomial.legendre.leggauss(inputs["haar_quadrature"]["polar_gauss_nodes"])
    phase = 2*np.pi*np.arange(phase_count)/phase_count
    rz = np.array([rot("z", t) for t in phase])
    matrices, weights = [], []
    for cosine, weight in zip(polar, w):
        rotations = (rz[:,None] @ rot("y", np.arccos(cosine))) @ rz
        directions = axes @ rotations.transpose(0,1,3,2)
        states = triples(directions)
        density = states.transpose(0,1,3,2) @ states / 6
        matrices.extend(density.reshape(-1,100))
        weights.extend([weight/(2*phase_count**2)]*phase_count**2)
    matrices = np.array(matrices)
    weights = np.array(weights)
    tau = weights @ matrices
    centered = matrices-tau
    # Reshuffle the averaged two-block density difference into the output order.
    gram = (centered.T * weights) @ centered
    delta = gram.reshape(10,10,10,10).transpose(0,2,1,3).reshape(100,100)
    S = np.eye(100).reshape(10,10,10,10).transpose(1,0,2,3).reshape(100,100)
    gap = 16/525
    norm = np.abs(np.linalg.eigvalsh(delta)).sum()
    assert abs(norm-gap) < 1e-12 and abs(np.trace(S@delta)-norm) < 1e-12
    assert np.linalg.eigvalsh(delta @ S)[0] > -1e-13
    assert abs(tau@tau-1/7) < 1e-12
    # Three of the historic scalar-projector tests. Conditional click rates
    # are binomial given the actual two directions, not iid after averaging.
    def old_effect(x, probabilities):
        p = x*x/3
        return float(np.sum(probabilities*(3*p*(1-p)**2+p**3)))
    z, weights_z = np.polynomial.legendre.leggauss(7)
    odd_six = old_effect((axes@axes.T).ravel(), np.ones(36)/36)
    odd_continuous = old_effect(z, weights_z/2)
    old_success = (1+odd_six-odd_continuous)/2
    assert abs(old_success-(0.5+2*gap/27)) < 1e-13
    f = inputs["test_common_frame_fraction"]
    return {"round":2357, "least_total_delivered_vectors_in_declared_unlabelled_task":6,
            "six_axis_relative_moment_six":"13/75","independent_uniform_moment_six":"1/7",
            "two_block_trace_norm":round(float(norm),12),
            "optimum_equal_prior_success":round(float(.5+norm/4),12),
            "historic_singlet_odd_record_success":round(old_success,12),
            "common_frame_mixture_equal_prior_success":round(float(.5+f*norm/4),12)}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    out = HERE / "results.json"
    raw = (json.dumps(calculate(), indent=2)+"\n").encode()
    if arg.parse_args().check:
        if raw != out.read_bytes():
            raise SystemExit("2357 mismatch")
    else:
        with out.open("xb") as file:
            file.write(raw)
    print("2357 independent recurrent frame discrimination verified")
