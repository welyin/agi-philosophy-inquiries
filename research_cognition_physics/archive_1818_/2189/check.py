"""Check a finite adjoint-frame certificate and a blind color-partner return."""
import argparse
from collections import Counter, deque
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
W = np.exp(2j*np.pi/3)
I = np.eye(3)
LABELS = [(a, b) for a in range(3) for b in range(3) if (a, b) != (0, 0)]


def check_close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def number(x):
    return round(float(np.real(x)), 12)


def action(name, a, b):
    """Exact signed permutation on X^a Z^b, with the phase in Z/3."""
    if name == "X":
        return a, b, -b
    if name == "Z":
        return a, b, a
    if name == "F":
        return -b, a, -a*b
    if name == "P":
        return a, 2*a+b, a*a
    raise ValueError(name)


def generator_images(name):
    result = []
    for a, b in LABELS:
        c, d, e = action(name, a, b)
        result.append((LABELS.index((c % 3, d % 3)), e % 3))
    return tuple(result)


def finite_frame(images):
    ident = tuple((i, 0) for i in range(8))
    depth = {ident: 0}
    queue = deque([ident])
    while queue:
        current = queue.popleft()
        for generator in images:
            target = tuple((generator[i][0], (j+generator[i][1]) % 3)
                           for i, j in current)
            if target not in depth:
                depth[target] = depth[current]+1
                queue.append(target)
    return depth


def matrix(image):
    out = np.zeros((8, 8), dtype=complex)
    for col, (row, phase) in enumerate(image):
        out[row, col] = W**phase
    return out


def gell_mann():
    basis = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        e = np.zeros((3, 3), dtype=complex)
        e[i, j] = 1
        basis.extend([(e+e.T)/np.sqrt(2), 1j*(e-e.T)/np.sqrt(2)])
    return basis+[np.diag([1., -1., 0.])/np.sqrt(2), np.diag([1., 1., -2.])/np.sqrt(6)]


def verify():
    x = np.roll(I, 1, axis=0)
    z = np.diag([1, W, W**2])
    f = W**np.outer(np.arange(3), np.arange(3))/np.sqrt(3)
    p = np.diag([1, W, W])
    gates = dict(zip(("X", "Z", "F", "P"), (x, z, f, p)))
    theta = np.pi/CFG["small_phase_denominator_in_pi"]
    small = np.diag([np.exp(1j*theta), 1, 1])
    # The fixed equal-coupling ring tritter and two parked diagonal phases.
    h = x+x.T
    e, vectors = np.linalg.eigh(h)
    contact = (vectors*np.exp(-2j*np.pi*e/9)) @ vectors.conj().T
    physical = p@contact@p
    check_close(physical/physical[0, 0], f.conj().T/f[0, 0])
    image = [generator_images(name) for name in CFG["frame"]]
    weyl = [np.linalg.matrix_power(x, a)@np.linalg.matrix_power(z, b) for a, b in LABELS]
    for name, perm in zip(CFG["frame"], image):
        for (i, phase), basis in zip(perm, weyl):
            check_close(gates[name]@basis@gates[name].conj().T, W**phase*weyl[i])
    depth = finite_frame(image)
    assert len(depth) == 216
    hist = Counter(depth.values())
    second_moment = Fraction(sum(d*d for d in depth.values()), len(depth))
    frame_limit = 1/np.sqrt(2*float(second_moment))
    assert CFG["frame_total_adjoint_error"] < frame_limit
    # Endomorphisms of the eight-dimensional complex traceless space.
    eye64 = np.eye(64)
    trace_vector = np.eye(8).ravel()/np.sqrt(8)
    avg = sum(np.kron(matrix(g), matrix(g).conj()) for g in depth)/len(depth)
    check_close(avg, np.outer(trace_vector, trace_vector))
    comm = [np.kron(matrix(g), matrix(g).conj())-eye64 for g in image]
    spectrum = np.linalg.eigvalsh(sum(c.conj().T@c for c in comm)/len(comm))
    assert abs(spectrum[0]) < 1e-12 and spectrum[1] > 0.01
    # Born data of a neutral maximally entangled pair with independent analyzers.
    b = gell_mann()
    partner = I.ravel()/np.sqrt(3)
    check_close([[np.trace(a@v) for v in b] for a in b], np.eye(8))
    transfers = {}
    for name, gate in dict(gates, S=small).items():
        psi = np.kron(gate, I)@partner
        transfer = np.array([[np.trace(a@gate@v@gate.conj().T) for v in b] for a in b])
        for i, a in enumerate(b):
            for j, v in enumerate(b):
                check_close(3*psi.conj()@np.kron(a, v.T)@psi, transfer[i, j])
        transfers[name] = transfer.real
    r = transfers["S"]
    rho = np.linalg.norm(r-np.eye(8), ord=2)
    check_close(rho, 2*np.sin(theta/2))
    threshold = 2*np.sin(np.pi/CFG["jordan_index"])
    e_small = CFG["small_gate_total_adjoint_error"]
    assert 0 < rho-e_small < rho+e_small < threshold
    n = CFG["held_out_repetitions"]
    psi = np.kron(np.linalg.matrix_power(small, n), I)@partner
    ret = abs(np.vdot(partner, psi))**2
    check_close(ret, (1+np.trace(np.linalg.matrix_power(r, n)))/9)
    hwidth = 8*n*e_small/9
    # Complete 2188 router of the old neutral root. Two fixed X visits flank
    # one loaded word S^n; its original B slot is the ordinary output flag.
    old = runpy.run_path(str(HERE.parent/"2188"/"check.py"))
    switched = old["analyse"](x, np.linalg.matrix_power(small, n), x)
    source_b0 = switched["source_B0_X"]
    check_close(source_b0, 2/3)
    source_width = (n*e_small+2*CFG["frame_total_adjoint_error"])/2
    u = CFG["expanded_word_repetitions"]
    medium = np.linalg.norm(np.linalg.matrix_power(r, u)-np.eye(8), ord=2)
    eu = CFG["expanded_word_total_adjoint_error"]
    hs_up = 2*np.sqrt(2)*np.arcsin((medium+eu)/2)
    assert 0 < medium-eu and hs_up < 1/np.sqrt(2)
    coarse_h = 0.001
    simultaneous_settings = 64*(len(image)+1)
    shots = math.ceil(2*math.log(2*simultaneous_settings/CFG["common_significance"])/coarse_h**2)
    return {"projective_frame_order": len(depth),
            "positive_word_shortest_lengths_histogram": dict(sorted(hist.items())),
            "mean_squared_word_length": str(second_moment),
            "frame_strict_uniform_error_limit_via_words": number(frame_limit),
            "frame_commutator_smallest_nonzero_rms_singular": number(np.sqrt(spectrum[1])),
            "all_320_pair_correlators_checked": True,
            "jordan_nontrivial_minimum_bound": number(threshold),
            "single_pulse_ad_distance": number(rho),
            "single_pulse_ad_distance_enclosure": [number(rho-e_small), number(rho+e_small)],
            "32_calls_ad_distance_independent_readout_interval": [number(medium-eu), number(medium+eu)],
            "normalized_SU3_lift_HS_to_center_upper_32_calls": number(hs_up),
            "coarse_pair_product_mean_halfwidth_iid": coarse_h,
            "coarse_sufficient_95pct_trials_per_setting_320_settings": shots,
            "held_out_neutral_pair_return": number(ret),
            "held_out_180_calls_probability_enclosure": [number(ret-hwidth), number(ret+hwidth)],
            "held_out_original_B0_no_inserted_quadrature": number(source_b0),
            "held_out_original_B0_enclosure": [number(source_b0-source_width), number(source_b0+source_width)],
            "fixed_hop_tritter_verified": True, "pure_projective_small_gate_order_ideal": 720}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(verify(), ensure_ascii=False, indent=2)+"\n").encode("utf8")
    destination = HERE/"results.json"
    if args.check:
        if destination.read_bytes() != data:
            raise SystemExit("Frozen output differs from independent recomputation")
    else:
        destination.write_bytes(data)
    print("2189 main", hashlib.sha256(data).hexdigest()[:12])

