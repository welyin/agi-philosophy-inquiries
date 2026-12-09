"""Finite fermionic Fock calculation for the signed, flavour-blind emission jump."""
import argparse
import json
from itertools import product
from math import asin, cos, pi, sin, sqrt
from pathlib import Path
import numpy as np

# The two flavour orbitals for each of lower band, excited band, receiver, sender.
V, E, T, S = (0, 1), (2, 3), (4, 5), (6, 7)
DIM = 256


def hop(state, source, destination):
    out = np.zeros_like(state)
    for mask in range(DIM):
        if not mask & (1 << source):
            continue
        intermediate = mask ^ (1 << source)
        if intermediate & (1 << destination):
            continue
        parity = (mask & ((1 << source)-1)).bit_count()
        parity += (intermediate & ((1 << destination)-1)).bit_count()
        out[intermediate | (1 << destination)] += (-1)**parity * state[mask]
    return out


def coherent_hop(state, source, destination):
    return sum(hop(state, i, j) for i, j in zip(source, destination))


def unit(mask):
    state = np.zeros(DIM, complex)
    state[mask] = 1
    return state


def calculate():
    sea_mask = (1 << V[0]) | (1 << V[1])
    sea = unit(sea_mask)
    excitons = [hop(sea, V[j], E[i]) for i, j in product(range(2), repeat=2)]
    jump_row = np.array([np.vdot(sea, coherent_hop(ex, E, V)) for ex in excitons])
    bright = np.array([1,0,0,1]) / sqrt(2)
    dark = np.array([[1,0,0,-1],[0,1,1,0],[0,1,-1,0]]) / sqrt(2)
    assert np.allclose(jump_row @ dark.T, 0)
    assert np.isclose(abs(jump_row @ bright)**2, 2)

    # The neutral receiver's reading denotes the flavour of an actual added electron.
    # amplitudes[out flavour, unknown in flavour, environment mark (removed flavour)]
    amplitudes = np.zeros((2,2,2), complex)
    for incoming in range(2):
        state = unit(sea_mask | (1 << S[incoming]))
        for mark in range(2):
            stored = hop(state, V[mark], T[mark]) / sqrt(2)
            excited = coherent_hop(stored, S, E)
            ground = coherent_hop(excited, E, V)
            for outgoing in range(2):
                amplitudes[outgoing,incoming,mark] = ground[sea_mask | (1 << T[outgoing])]
    transfer = amplitudes.sum(axis=2)
    assert np.allclose(transfer, transfer[0,0]*np.eye(2))
    assert np.isclose(abs(transfer[0,0])**2, .5)
    reference = np.eye(2).reshape(4) / sqrt(2)
    entangled_output = []
    for overlap in (0., .4, 1.):
        # Two possible marks are prepared with dot product overlap.
        marks = np.array([[1., 0.], [overlap, sqrt(1-overlap**2)]])
        reduced = np.zeros((4,4), complex)
        for env in range(2):
            kraus = amplitudes @ marks[:,env]
            partner_and_receiver = np.kron(np.eye(2),kraus) @ reference
            reduced += np.outer(partner_and_receiver, partner_and_receiver.conj())
        absolute = np.trace(reduced).real
        reduced /= absolute
        partial_transpose = reduced.reshape((2,2,2,2)).transpose((0,3,2,1)).reshape((4,4))
        negativity = -np.minimum(0, np.linalg.eigvalsh(partial_transpose)).sum()
        fidelity = np.vdot(reference, reduced @ reference).real
        assert np.allclose([absolute, fidelity, negativity], [.5, (1+overlap)/2, overlap/2])
        entangled_output.append({"mark_overlap":overlap, "success_over_bright":absolute/2,
                                 "partner_bell_fidelity":fidelity,"partner_negativity":negativity})

    q, a, c, tz = pi/2, .25, sqrt(.9471875*1.0288), .35
    frequency = 2*c*sin(q*a/2)/a
    p = asin((frequency-2.5)/(4*tz*sin(q/2))) - q/2
    electron, hole = -2*tz*cos(p+q), -2*tz*cos(p)
    assert abs(2.5+electron-hole-frequency) < 1e-13
    current = [d-.25*(1-d) for d in (.5,.25)]
    return {"lower_full_sea_masks_nonzero":sea_mask,
            "q":q,"frequency":frequency,"hole_momentum":p,"electron_momentum":p+q,
            "dimensionless_reduced_x_current":current,
            "x_emission_rate_ratio":(current[0]/current[1])**2,
            "row_on_exciton_basis":jump_row.real.tolist(),
            "orthonormal_dark_squared_amplitudes":(abs(jump_row @ dark.T)**2).tolist(),
            "bright_squared_amplitude":float(abs(jump_row @ bright)**2),
            "transfer_matrix_up_to_a_common_phase":(transfer*np.sign(transfer[0,0].real)).real.tolist(),
            "entangled_sender_data":entangled_output}


def clean(v):
    if isinstance(v, dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return float(f"{v:.12g}") if isinstance(v, (float,np.floating)) else v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    results = clean(calculate())
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert results == json.loads(path.read_text(encoding="utf-8"))
        print("3260 independent check passed")
    else:
        path.write_text(json.dumps(results,indent=2) + "\n", encoding="utf-8")

