"""Two coincident spin readouts and a finite Hubbard contact after a hole quench."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def annihilate(mode):
    a = np.zeros((16, 16))
    bit = 1 << mode
    for state in range(16):
        if state & bit:
            lower_modes = (state & (bit - 1)).bit_count()
            a[state ^ bit, state] = (-1) ** lower_modes
    return a


def read_at(tunnel, interaction, pulse_ms):
    # Quantities in cycles/s, time in milliseconds. Full four-mode Fock space.
    a = [annihilate(i) for i in range(4)]
    n = [op.T @ op for op in a]
    hopping = a[0].T @ a[2] + a[1].T @ a[3]
    double = n[0] @ n[1] + n[2] @ n[3]
    h = interaction * double - tunnel * (hopping + hopping.T)
    levels, vectors = np.linalg.eigh(h)
    evolution = (vectors * np.exp(-2j * np.pi * levels * pulse_ms / 1000)) @ vectors.T
    # Up-up, up-down, down-up, down-down .. one per well.
    one_each = np.eye(16)[:, [5, 9, 6, 10]]
    evolved = evolution @ one_each
    return np.real_if_close(evolved.conj().T @ double @ evolved)


def test():
    t = 250.0
    u = 15.0 * t
    gap = math.hypot(u, 4 * t)
    peak_ms = 500 / gap
    gain = (4 * t / gap) ** 2
    singlet = np.array([0., 1., -1., 0.]) / math.sqrt(2)
    triplet0 = np.array([0., 1., 1., 0.]) / math.sqrt(2)
    ps = np.outer(singlet, singlet)
    pt = np.outer(triplet0, triplet0)
    anti = ps + pt
    zz = np.diag([1., -1., -1., 1.])
    pi = np.diag([1., -1., 1., -1.])
    for fraction in [0., .23, .95, 1., 1.05, 1.77, 2.]:
        read = read_at(t, u, peak_ms * fraction)
        scale = gain * math.sin(math.pi * fraction / 2) ** 2
        assert np.allclose(read, scale * ps, atol=2e-14, rtol=0)
        gated = (read + pi @ read @ pi) / 2
        assert np.allclose(gated, scale * (np.eye(4) - zz) / 4, atol=2e-14, rtol=0)
    defect = .1
    phase = np.diag([1., -np.exp(1j * defect), 1., -np.exp(1j * defect)])
    discrepancy = (ps + phase.conj().T @ ps @ phase - anti) / 2
    assert abs(np.linalg.norm(discrepancy, 2) - abs(math.sin(defect/2)) / 2) < 1e-14

    # With an untouched partner and a non-normalized accepted state, the
    # probability identity is an equality of unnormalized remote states.
    rng = np.random.default_rng(2461)
    joint = rng.normal(size=(12, 5)) + 1j * rng.normal(size=(12, 5))
    rho = joint @ joint.conj().T
    rho *= .61 / np.trace(rho)
    rho = rho.reshape(4, 3, 4, 3)
    reduced = lambda e: np.einsum('ab,bjak->jk', e, rho)
    actual = (reduced(ps) + reduced(pi @ ps @ pi)) / 2
    account = (reduced(np.eye(4)) - reduced(zz)) / 4
    assert np.allclose(actual, account, atol=1e-14, rtol=0)

    # Exact bounds from the unnormalized populations of the two opposite spins.
    b, c = .4, .1
    vals = []
    for coherence in [math.sqrt(b*c), -math.sqrt(b*c)]:
        state = np.diag([.25, b, c, .25]); state[1, 2] = state[2, 1] = coherence
        assert np.linalg.eigvalsh(state).min() > -1e-14
        vals.append(float(np.trace(state @ ps)))
    assert np.allclose(vals, [.05, .45])
    near_peak = math.cos(.05*math.pi/2)**2
    return {"round":2461,"independent":True,"model_t_over_h_Hz":t,
            "model_U_over_t":u/t,"first_contact_peak_ms":round(peak_ms,12),
            "peak_gain":round(gain,12),"zero_crossing_randomized_conditional_rate":round(gain/4,12),
            "singlet_vs_triplet0_unmarked_contact_peak":[round(gain,12),0.],
            "single_axis_example_singlet_range":[round(x,12) for x in vals],
            "timing_within_five_percent_peak_min_gain_fraction":round(near_peak,12),
            "phase_error_0p1_rad_peak_conditional_probability_budget":round(gain*math.sin(.05)/2,12)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    checking = parser.parse_args().check
    data = (json.dumps(test(), indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()
    p = HERE/'independent_results.json'
    if checking or p.exists():
        assert p.read_bytes() == data
    else:
        with p.open('xb') as out:
            out.write(data)
    print('2461 independent', hashlib.sha256(data).hexdigest()[:12])
