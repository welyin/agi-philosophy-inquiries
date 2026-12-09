"""Round 3675. Momentum-quench channel and its sharp rank-four leakage bound."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(8, dtype=complex)


def matrices():
    # Fermionic creation signs directly in the eight occupation-word basis.
    create = []
    beta = np.zeros_like(IDENTITY)
    for axis in range(3):
        c = np.zeros_like(IDENTITY)
        for word in range(8):
            if not (word >> axis) & 1:
                preceding = (word & ((1 << axis) - 1)).bit_count()
                c[word + (1 << axis), word] = (-1)**preceding
        create.append(c)
    for word in range(8):
        beta[word, word] = (-1)**word.bit_count()
    return np.array([c+c.conj().T for c in create] +
                    [1j*(c-c.conj().T) for c in create] + [beta])


def pulses(q, mass, hop, gamma):
    coefficients = []
    energies = []
    for axis, sign in [(-1, 0)] + [(axis, sign) for axis in range(3) for sign in (-1, 1)]:
        v = np.zeros(7)
        v[-1] = mass
        if axis >= 0:
            v[axis] = sign * hop * math.sin(q)
            v[axis+3] = 2 * hop * math.sin(q/2)**2
        energies.append(np.linalg.norm(v))
        coefficients.append(v/energies[-1])
    vectors = np.array(coefficients)
    return vectors, np.einsum("is,sab->iab", vectors, gamma), energies


def leak(p, h):
    out = (IDENTITY-p) @ h @ p
    return float(np.linalg.norm(out, "fro")**2/4)


def results():
    gamma = matrices()
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    mass, hop, q = 0.25, 1.0, math.pi/2
    # This witness registers the same unstrained laboratory point as the main protocol.
    assert cfg["round"] == 3675
    v, group, energies = pulses(q, mass, hop, gamma)
    gram = v.T @ v / len(v)
    weights, axes = np.linalg.eigh(gram)
    c0, c1 = np.einsum("sv,sab->vab", axes[:, :2], gamma)
    t_best = 1j*c0@c1
    p_best = (IDENTITY+t_best)/2
    assert np.allclose(p_best@p_best, p_best) and abs(np.trace(p_best)-4)<1.e-12
    measured = [leak(p_best, h) for h in group]
    channel = sum(np.kron(h.conj(), h) for h in group)/len(group)
    channel_eigs = np.linalg.eigvalsh(channel)
    bound = float(weights[0]+weights[1])
    assert np.isclose(channel_eigs[-1], 1) and np.isclose((1-channel_eigs[-2])/2, bound)
    assert np.isclose(sum(measured)/len(measured), bound)
    samples = {}
    for name, axis in [("coordinate", [1,0,0]), ("body_diagonal", [1,1,1])]:
        n = np.array(axis)/np.linalg.norm(axis)
        t = 1j*sum(n[i]*gamma[3+(i+1)%3]@gamma[3+(i+2)%3] for i in range(3))
        p = (IDENTITY+t)/2
        row = [leak(p,h) for h in group[2::2]]
        theory = (1-n**2) * (2*math.sin(q/2)**2*hop/energies[1])**2
        assert np.allclose(row, theory)
        # A single central positive-energy excess can realize the same difference.
        both = p @ ((IDENTITY+gamma[-1])/2)
        assert np.isclose(np.trace(both),2)
        candidate = np.linalg.eigh(both)[1][:,-1]
        for h, prob in zip(group[2::2], row):
            assert np.isclose(np.linalg.norm((IDENTITY-p)@h@candidate)**2, prob)
        samples[name] = row
    high = json.loads((HERE.parent/"3674"/"inputs.json").read_text(encoding="utf-8-sig"))
    bandwidth = high["minimum_hopping_MeV"]
    ceiling = {str(p): (p/(2*bandwidth))**2 for p in [3,150]}
    return {
        "m_over_J": mass/hop, "q": q,
        "seven_gram_weights": list(weights),
        "seven_settings_sharp_unconditional_code_bound": bound,
        "sorted_channel_radius_on_traceless_second_largest": float(channel_eigs[-2]),
        "attaining_code_seven_mean": sum(measured)/len(measured),
        "soft_code_three_pulse_examples": samples,
        "soft_code_sharp_minimax_three": sum(samples["body_diagonal"])/3,
        "low_window_single_quench_bound_by_pmax_MeV":ceiling,
    }


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-12,abs_tol=2e-28)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=results()
    if args.check:
        assert close(out,json.loads((HERE/"independent_results.json").read_text(encoding="utf-8")))
        print("3675 seven original pulses and low-window single-quench bounds passed")
    else:
        print(json.dumps(out,indent=2,allow_nan=False))
