"""Exact triangles, and the address-conditioned Markov receiver on the same triangle."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(value):
    return round(float(value), 10)


def receiving(gamma, site):
    def laplace(k):
        return gamma / (gamma - 1j * k)

    c3 = laplace(3).real
    if site == 0:
        probability = (5 + 4 * c3) / 9
        coherence = (laplace(-4) + 4 * laplace(-1) + 4 * laplace(2)) / 9
    else:
        probability = 2 * (1 - c3) / 9
        coherence = (laplace(-4) - 2 * laplace(-1) + laplace(2)) / 9
        if site == 1:
            coherence = -coherence
    visibility = coherence / probability
    return probability, (1 + visibility.real) / 2, visibility.imag, (1 + abs(visibility)**2) / 2


def at_port(gamma, site):
    keys = ("address_probability", "original_full_item_excitation", "exchange_Y", "pair_purity")
    return dict(zip(keys, map(rounded, receiving(gamma, site))))


def compute():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    n = cfg["clock_sites"]
    tol = cfg["tolerance"]
    basis = cfg["material_basis"]
    swap = np.eye(4)[[basis.index(word[::-1]) for word in basis]]
    eye = np.eye(4)
    h = np.zeros((n, 4, n, 4))
    for a, b in cfg["ordinary_edges"]:
        h[a, :, b, :] = h[b, :, a, :] = eye
    a, b = cfg["exchange_edge"]
    h[a, :, b, :] = h[b, :, a, :] = swap
    h = h.reshape(12, 12)
    energies, vecs = np.linalg.eigh(h)
    unique, multiplicities = np.unique(energies.round().astype(int), return_counts=True)
    assert list(zip(unique, multiplicities)) == [(-2, 1), (-1, 6), (1, 2), (2, 3)]
    assert np.allclose((h @ h)[:4, :4], 2 * eye, atol=tol)
    x_return = 2 * math.pi / 3

    def clock_blocks(x):
        return ((vecs * np.exp(-1j*x*energies)) @ vecs.conj().T)[:, :4].reshape(n, 4, 4)

    dest = basis.index(cfg["original_full_item"])
    partner = basis.index(cfg["original_full_item"][::-1])
    for k in range(4):
        stage = clock_blocks(k*x_return)
        expected = math.cos(k*x_return)*eye + 1j*math.sin(k*x_return)*swap
        assert np.linalg.norm(stage[0] - expected) < tol
        assert np.linalg.norm(stage[1:]) < tol
    for x in (0, .19, .83, x_return/2, x_return, 2.7):
        a = (np.exp(-2j*x) + 2*np.exp(1j*x)) / 3
        b = (np.exp(-2j*x) - np.exp(1j*x)) / 3
        plus, minus = (eye+swap)/2, (eye-swap)/2
        predicted = [a*plus+a.conjugate()*minus, b*plus-b.conjugate()*minus,
                     b*plus+b.conjugate()*minus]
        assert np.linalg.norm(clock_blocks(x) - predicted) < tol
    ideal = clock_blocks(x_return)[0, :, dest]
    y_ideal = 2*(ideal[dest].conjugate()*ideal[partner]).imag
    assert abs(y_ideal+math.sqrt(3)/2) < tol

    # Independent spectral integral of the full twelve-state Hamiltonian; no time grid.
    def numerical_port(gamma, site):
        amp = vecs[4*site:4*site+4, :] * vecs[dest, :].conjugate()
        diff = energies[:, None] - energies[None, :]
        conditional = (amp @ (gamma/(gamma+1j*diff))) @ amp.conjugate().T
        mass = conditional.trace().real
        rho = conditional / mass
        return [mass, rho[dest, dest].real, 2*rho[partner, dest].imag, np.trace(rho @ rho).real]

    lo, hi = 0.0, 4.0
    for _ in range(60):
        y = (lo + hi) / 2
        if y**3 + 9*y*y + 24*y < 64:
            lo = y
        else:
            hi = y
    matched_gamma = math.sqrt((lo+hi)/2)
    for gamma in [*cfg["checks_at_gamma"], matched_gamma]:
        assert abs(sum(receiving(gamma, j)[0] for j in range(n)) - 1) < tol
        for j in range(n):
            assert np.max(np.abs(np.array(numerical_port(gamma, j))-receiving(gamma, j))) < tol
    assert abs(receiving(matched_gamma, 2)[1] - .25) < tol
    return {"single_clock_quantum": 1, "active_clock_addresses": n,
            "remaining_46_spectator_cell_occupations_after_borrowing": {"full":21, "empty":22},
            "clock_matter_spectrum_J": dict(zip(map(str, unique.tolist()), multiplicities.tolist())),
            "initial_interaction_variance_J_squared":2,
            "first_return_x":rounded(x_return), "halfway_address_probabilities":[1/9,4/9,4/9],
            "return_original_full_item_excitation":rounded(abs(ideal[dest])**2),
            "return_exchange_Y":rounded(y_ideal), "return_pair_purity":1,
            "receiver_all_addresses_at_gamma_1":[at_port(1, j) for j in range(n)],
            "matched_address_2":{"gamma":rounded(matched_gamma), **at_port(matched_gamma, 2)},
            "matched_same_clock_address_0":at_port(matched_gamma, 0)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), ensure_ascii=False, indent=2) + "\n").encode()
    result = HERE / "results.json"
    if args.check or result.exists():
        if result.read_bytes() != data:
            raise SystemExit("2399 result mismatch")
    else:
        with result.open("xb") as stream:
            stream.write(data)
    print("2399", hashlib.sha256(data).hexdigest()[:12])
