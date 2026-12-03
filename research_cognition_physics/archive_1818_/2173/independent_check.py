"""Check one passage of a single energy ladder through the actual 2172 code."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WORDS = [w for w in itertools.product(range(2), repeat=3) if sum(w) <= 2]
INDEX = {w: i for i, w in enumerate(WORDS)}
BANK = [2 - sum(w) for w in WORDS]
IDENTITY = np.eye(2, dtype=complex)


def vector(terms):
    v = np.zeros(len(WORDS), complex)
    for word, weight in terms.items():
        v[INDEX[word]] = weight
    return v / np.linalg.norm(v)


E0 = vector({(0, 0, 0): 1, (1, 1, 0): 1})
E1 = vector({(1, 0, 0): 1, (0, 1, 0): -1})
D1 = vector({(1, 0, 0): 1, (0, 1, 0): 1, (0, 0, 1): -2})


def contact(site, blocks, vacuum_phase=1):
    """One physical two-body unitary. Spectators sharing a doublet see the same block."""
    u = np.zeros((len(WORDS), len(WORDS)), complex)
    for j, word in enumerate(WORDS):
        local_energy = word[site] + BANK[j]
        if local_energy == 0:
            u[j, j] = vacuum_phase
            continue
        for occupied in (0, 1):
            dest = list(word)
            dest[site] = occupied
            u[INDEX[tuple(dest)], j] = blocks[local_energy - 1][occupied, word[site]]
    assert np.allclose(u.conj().T @ u, np.eye(len(u)), atol=2e-14, rtol=0)
    return u


def event(v, sites):
    return sum(abs(v[i]) ** 2 for i, w in enumerate(WORDS)
               if all(w[site] == bit for site, bit in sites.items()))


def random_block(rng):
    c = math.sqrt(rng.random())
    s = math.sqrt(1-c*c)
    phase = [cmath.exp(2j*math.pi*rng.random()) for _ in range(3)]
    return phase[0]*np.array([
        [phase[1]*c, phase[2]*s],
        [-phase[2].conjugate()*s, phase[1].conjugate()*c],
    ])


def c_first_bounds(tolerance):
    s_min = 2/3 - tolerance
    a = math.sqrt(2*tolerance/s_min)
    b = math.sqrt(1-2*tolerance)
    # b <= sqrt(1-t) + a sqrt(t). Solve its upper root in sqrt(t).
    t_max = ((a*b + math.sqrt(1+a*a-b*b))/(1+a*a))**2
    assert t_max < 0.5
    held_min = s_min/2*(math.sqrt(1-t_max)-math.sqrt(t_max))**2
    return t_max, held_min


def check_arbitrary_phases():
    rng = random.Random(2173)
    for order in itertools.permutations(range(3)):
        first, middle, last = order
        for _ in range(48):
            blocks = [[random_block(rng), random_block(rng)] for _ in order]
            u = np.eye(len(WORDS), dtype=complex)
            for site, pair in zip(order, blocks):
                u = contact(site, pair, cmath.exp(2j*math.pi*rng.random())) @ u
            x, y = u @ E0, u @ E1
            if first != 2:
                assert abs(event(x, {first: 1}) + event(y, {first: 1}) - 1) < 2e-14
                continue
            s = abs(blocks[0][0][1, 0])**2
            r = abs(blocks[1][0][0, 1])**2
            t = abs(blocks[2][0][1, 0])**2
            assert abs(event(y, {2: 1})-s) < 2e-14
            assert abs(event(y, {2: 1, middle: 1})-s*(1-r)/2) < 2e-14
            p0 = event(x, {2: 0, middle: 1, last: 0})
            p1 = event(y, {2: 1, last: 1})
            upper = (math.sqrt(1-t)+math.sqrt((1-r)*t))**2/2
            lower = s*(math.sqrt(1-t)-math.sqrt(r*t))**2/2
            assert p0 <= upper+2e-14 and p1 >= lower-2e-14


def calculate():
    assert all(b + sum(w) == 2 for w, b in zip(WORDS, BANK))
    check_arbitrary_phases()
    first_mean = (event(E1, {0: 1}) + event(D1, {0: 1}))/2
    assert abs(first_mean-1/3) < 1e-14
    s = 2/3
    c_gate = np.array([[math.sqrt(1-s), -math.sqrt(s)],
                       [math.sqrt(s), math.sqrt(1-s)]])
    middle_lower = np.array([[0, -1], [1, 0]])
    middle_upper = np.array([[0, 1], [1, 0]])
    u = (contact(1, [IDENTITY, IDENTITY]) @ contact(0, [middle_lower, middle_upper])
         @ contact(2, [c_gate, IDENTITY]))
    assert np.allclose(u @ E0, E1, atol=1e-14, rtol=0)
    y = u @ E1
    actual = [event(u @ E0, {2: 0, 0: 1, 1: 0}), event(y, {2: 1}),
              event(y, {2: 1, 0: 1}), event(y, {2: 1, 1: 1})]
    ideal = [event(E1, {2: 0, 0: 1, 1: 0}), event(D1, {2: 1}),
             event(D1, {2: 1, 0: 1}), event(D1, {2: 1, 1: 1})]
    assert np.allclose(actual, [0.5, s, 0, 1/3]) and np.allclose(ideal, [0.5,s,0,0])
    tmax, held = c_first_bounds(0.02)
    assert 0.03268 < held < 0.03269 and held > 0.02
    assert c_first_bounds(0) == (0, 1/3)
    return {
        "shell_dimension": len(WORDS),
        "externally_fixed_orders_checked": 6,
        "phase_randomized_unitary_checks_per_order": 48,
        "A_or_B_first_occupation_Bell_input": 0.5,
        "desired_A_or_B_occupation_Bell_input": round(first_mean, 12),
        "C_A_B_probability_rows": {
            "order": ["e0_C0_A1_B0", "e1_C1", "e1_C1_A1", "e1_C1_B1_held"],
            "desired": [round(p,12) for p in ideal],
            "explicit_three_visits": [round(p,12) for p in actual],
        },
        "calibration_tolerance_probability": 0.02,
        "last_lower_doublet_flip_upper": round(tmax, 12),
        "held_joint_probability_lower": round(held, 12),
        "input_independent_classical_mixture_Bell_projection_upper_conservative":
            1-(0.02/2)**2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(calculate(), ensure_ascii=False, indent=2)
    dest = HERE / "independent_results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8")) == json.loads(data)
    else:
        dest.write_text(data + "\n", encoding="utf-8")
    print("2173 independent PASS", hashlib.sha256(data.encode()).hexdigest()[:12])
