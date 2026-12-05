"""Read same-tree split singlets with local number-preserving operations."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def vector(bits, phases):
    return np.exp(1j * bits @ phases) / math.sqrt(len(bits))


def projector(state):
    return np.outer(state, state.conj())


def evaluate(phases_left, phases_right):
    """Resolve local number, Alice's Fourier outcome and Bob's two pure states."""
    n = len(phases_left)
    distance = unambiguous = 0.0
    qfi = np.zeros((n, n))
    overlaps = []
    for q in range(n + 1):
        sets = list(combinations(range(n), q))
        bits = np.array([[int(i in subset) for i in range(n)] for subset in sets])
        d = len(bits)
        weight = d / 2**n
        a, b = (vector(bits, phi) for phi in (phases_left, phases_right))
        overlap = abs(np.vdot(a, b))
        overlaps.append(overlap)
        delta = projector(a) - projector(b)
        trace_distance = np.sum(abs(np.linalg.eigvalsh(delta))) / 2
        assert np.isclose(trace_distance, math.sqrt(max(0, 1 - overlap**2)), atol=4e-8)
        distance += weight * trace_distance
        if overlap < 1 - 1e-11:
            a_perp = a - np.vdot(b, a) * b
            b_perp = b - np.vdot(a, b) * a
            denom = (1 - overlap**2) * (1 + overlap)
            accept_a, accept_b = projector(a_perp)/denom, projector(b_perp)/denom
            assert np.linalg.eigvalsh(np.eye(d) - accept_a - accept_b)[0] > -1e-10
            assert abs(np.vdot(b, accept_a @ b)) < 1e-10
            assert abs(np.vdot(a, accept_b @ a)) < 1e-10
            ua, ub = np.vdot(a, accept_a @ a).real, np.vdot(b, accept_b @ b).real
            assert np.isclose(ua, 1-overlap) and np.isclose(ua, ub)
            unambiguous += weight * (ua + ub) / 2
        # Complementary addresses at Bob are ordered by Alice's subset here.
        for j in range(d):
            row = np.exp(2j * math.pi * j * np.arange(d) / d) / math.sqrt(d)
            for v in (a, b):
                conditional = row.conj() * v
                assert np.isclose(np.vdot(conditional, conditional), 1/d)
                assert np.allclose(d * row * conditional, v)
        derivatives = 1j * bits.T * a
        perpendicular = derivatives - (derivatives @ a.conj())[:, None] * a
        qfi += 4 * weight * (perpendicular.conj() @ perpendicular.T).real
    assert np.allclose(qfi, np.eye(n) - np.ones((n,n)) / n)
    return (1+distance)/2, unambiguous, overlaps, qfi


def two_pair_local_read():
    """Actual two-mode analysers per station; return the other two pairs unchanged."""
    mode = np.eye(4)
    mode[1:3, 1:3] = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    results = []
    for sign in (1, -1):
        # Left two-site word x, right complementary word 3-x.
        pair = np.zeros((4,4))
        for x in range(4):
            pair[x,3-x] = (-1)**x.bit_count() * sign**(x & 1) / 2
        out = mode @ pair @ mode.T
        same = abs(out[1,1])**2 + abs(out[2,2])**2
        opposite = abs(out[1,2])**2 + abs(out[2,1])**2
        assert np.allclose([same, opposite], [.5, 0] if sign == 1 else [0, .5])
        # Explicit two untouched singlets and an isolated entangled root/partner.
        singlet = np.array([0, 1, -1, 0]) / math.sqrt(2)
        original = np.kron(np.kron(singlet, singlet), [1/math.sqrt(3),0,0,1j*math.sqrt(2/3)])
        full_state = np.outer(out.ravel(), original)
        for row in full_state:
            prob = np.vdot(row,row).real
            if prob > 1e-14:
                assert np.isclose(abs(np.vdot(row, original))**2, prob)
        results.append([same, opposite])
    return results


def main():
    single = {}
    for n in range(1,5):
        marked = np.zeros(n)
        marked[0] = math.pi
        p, u, overlap, f = evaluate(np.zeros(n), marked)
        baseline = sum(math.comb(n,q) * math.sqrt(q*(n-q)) for q in range(n+1)) / (n*2**n)
        assert np.isclose(p, .5 + baseline)
        single[str(n)] = dict(minimum_error_correct=p, unambiguous=u, signal_qfi=f[0,0])
    phase = np.arange(4) * (math.pi/4)
    p, u, overlap, kernel = evaluate(phase, -phase)
    assert np.allclose(overlap, [1,0,0,0,1])
    assert np.isclose(p, 15/16) and np.isclose(u, 7/8)
    # One common unknown phase versus four independent unknown phases have
    # identical full reduced states of each physical pair and all address counts.
    states = []
    count = np.array([x.bit_count() for x in range(16)])
    bits = np.array([[(x >> j) & 1 for j in range(4)] for x in range(16)])
    for angles in (phase, -phase):
        rho = projector(vector(bits, angles)) * (count[:,None] == count[None,:])
        states.append(rho)
        independent = np.diag(np.diag(rho))
        assert np.allclose(independent, np.eye(16)/16)
        for station_pair in range(4):
            reduced = np.zeros((2,2),complex)
            for x in range(16):
                for y in (x, x ^ (1 << station_pair)):
                    reduced[bits[x,station_pair], bits[y,station_pair]] += rho[x,y]
            assert np.allclose(reduced, np.eye(2)/2)
    assert np.isclose(np.sum(abs(np.linalg.eigvalsh(states[0]-states[1])))/2, 7/8)
    assert np.allclose(states[0].conj(), states[1])
    phase_error = .05
    ideal_overlap_sq = math.cos(phase_error/2)**8
    wrong_flag_bound = 1 - ideal_overlap_sq
    # Four independent imposed offsets in the interval need not be random;
    # the product overlap is bounded for each realised vector of offsets.
    for signs in range(16):
        errors = phase_error * (2*bits[signs]-1)
        assert abs(np.vdot(vector(bits, phase), vector(bits, phase+errors)))**2 >= ideal_overlap_sq-1e-13
    # A definite local charge-shift Kraus can never return all k reference
    # pairs on a conclusive outcome: the two edge input sectors give zero.
    for n in range(2,8):
        reference_support = set(range(n))
        for shift in range(-2*n,2*n+1):
            assert not reference_support <= {q+shift for q in range(1,n)}
    supply = json.loads((HERE.parent/"2274"/"results.json").read_bytes())
    ready = supply["four_input_pairs_from_one_sixteen_leaf_success"]
    assert np.isclose(ready, 1/9)
    ready = 1/9
    return {
        "counts": "N includes the phase-written sensing pair; other pairs are references",
        "one_written_pair": single,
        "four_paths": dict(
            local_number_block_overlap_modulus=overlap,
            signed_gradient_correct=p, signed_gradient_unambiguous=u,
            unambiguous_per_loaded_sixteen_leaf=u*ready,
            independent_uniform_phase_correct=.5,
            relative_phase_qfi_matrix=kernel.tolist(),
            per_site_gradient_qfi=float(np.arange(4) @ kernel @ np.arange(4)),
            per_pair_phase_error_rad=phase_error,
            wrong_conclusive_flag_upper=wrong_flag_bound,
            guessing_correct_lower=p-math.sqrt(wrong_flag_bound),
        ),
        "consume_two_and_return_two": dict(
            even_odd_clicks_given_phase_zero_pi=two_pair_local_read(),
            unambiguous_per_loaded_sixteen_leaf=.5*ready,
            inconclusive_per_ready=.5,
        ),
    }


def canonical(value):
    if isinstance(value, dict):
        return {k: canonical(v) for k,v in value.items()}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, (float,np.floating)):
        r = round(float(value), 11)
        return 0.0 if r == 0 else r
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(canonical(main()), indent=2, sort_keys=True) + "\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2277 independent result mismatch")
    else:
        path.write_bytes(data)
    print("2277 independent " + sha256(data).hexdigest()[:12])
