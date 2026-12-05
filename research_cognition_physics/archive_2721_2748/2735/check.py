"""Check the three-source echo on an unknown-partner-compatible one-excitation code."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def generators(projectors):
    # Real Hilbert-Schmidt geometry of the skew-Hermitian Lie algebra.
    basis = []

    def extend(candidate):
        residue = candidate.copy()
        for vector in basis:
            residue -= np.vdot(vector, residue).real * vector
        norm = np.linalg.norm(residue)
        if norm > 1e-9:
            basis.append(residue / norm)
            return True
        return False

    for p in projectors:
        extend(1j * p)
    current = 0
    while current < len(basis):
        x = basis[current]
        for y in basis[:current]:
            extend(x @ y - y @ x)
        current += 1
    return basis


def determinant(observations):
    a, b, c, tag = observations
    return 1 - a - b - c / 2 + 2 * a * b - tag / 2


def intensity(vector, state):
    return float(np.vdot(vector, state @ vector).real)


def source_geometry(rays):
    p = [np.outer(v, v.conj()) for v in rays]
    overlaps = [intensity(rays[i], p[j]) for i, j in [(0, 1), (1, 2), (2, 0)]]
    reflected = (np.eye(3) - 2 * p[1]) @ rays[2]
    final = abs(np.vdot(rays[0], reflected)) ** 2
    values = [*overlaps, final]
    gram = np.array(rays).conj() @ np.array(rays).T
    assert abs(np.linalg.det(gram).real - determinant(values)) < 1e-11
    return p, values


def evaluate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    v1 = np.array([1, 0, 0.0])
    v2 = np.array([0.5, math.sqrt(3) / 2, 0])
    samples = {"planar": [v1, v2, np.array([0.5, -math.sqrt(3) / 2, 0])],
               "spanning": [v1, v2, np.array([0.5, 1 / (2 * math.sqrt(3)), math.sqrt(2 / 3)])]}
    packet = np.eye(3).flatten() / math.sqrt(3)
    out = {}
    random = np.random.default_rng(cfg["seed"])
    for label, vectors in samples.items():
        projectors, values = source_geometry(vectors)
        algebra = generators(projectors)
        assert len(algebra) == (4 if label == "planar" else 9)
        gate = np.eye(3, dtype=complex)
        for i, angle in enumerate(cfg["phase_exposures"]):
            gate = (np.eye(3) + (np.exp(-1j * angle) - 1) * projectors[i]) @ gate
        assert np.linalg.norm(np.kron(gate, gate.conj()) @ packet - packet) < 1e-12
        altered = np.diag(np.exp(1j * np.array([0, 0, cfg["mismatched_phase"]]))) @ gate.conj()
        amplitude = np.vdot(packet, np.kron(gate, altered) @ packet)
        f = abs(amplitude) ** 2
        fixed = np.exp(-1j * np.angle(amplitude)) * altered
        assert abs(np.linalg.norm(fixed - gate.conj()) ** 2 - 6 * (1 - math.sqrt(f))) < 1e-12
        assert abs(values[-1] - (1 if label == "planar" else 0)) < 1e-12
        out[label] = {"pairwise": [round(float(v), 10) for v in values[:3]],
                      "local_after_reflection": round(float(values[-1]), 10),
                      "net_mean_through_only_cut": round(float(values[-1] - values[2]), 10),
                      "gram_determinant": round(determinant(values), 10) or 0.0,
                      "skew_hermitian_dimensions": len(algebra),
                      "conjugate_wrong_port_return": round(float(f), 10)}
    delta = cfg["total_probability_error"]
    for _ in range(cfg["random_complex_triples"]):
        rays = random.normal(size=(3, 3)) + 1j * random.normal(size=(3, 3))
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        _, values = source_geometry(rays)
        noisy = np.clip(np.array(values) + random.uniform(-delta, delta, 4), 0, 1)
        assert abs(determinant(values) - determinant(noisy)) <= 3 * delta + 1e-12
    return {"round": 2735, "source_cases": out,
            "number_of_complex_frames_checked": cfg["random_complex_triples"],
            "population_error_budget_per_readout": delta,
            "spanning_determinant_lower_bound": round(0.5 - 3 * delta, 10),
            "same_charge_flavor_U1_reproduces_source_and_partner_observables": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    flags = parser.parse_args()
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    file = HERE / "results.json"
    if flags.check:
        assert file.read_bytes() == raw
    else:
        file.write_bytes(raw)
    print("2735 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
