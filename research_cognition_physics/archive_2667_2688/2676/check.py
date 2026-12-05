"""Nine-leaf distributed checks and delayed choice of the receiving leaf."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

basis = np.arange(512)
I = np.eye(2)
X = I[::-1]
Z = np.diag([1, -1])
H = np.array([[1, 1], [1, -1]])/np.sqrt(2)
groups = [7, 7 << 3, 7 << 6]
code = np.zeros((512, 2))
for j in range(8):
    word = sum(mask for b, mask in enumerate(groups) if j & (1 << b))
    code[word] = [1, (-1)**j.bit_count()]
code /= np.sqrt(8)
parity = np.array([j.bit_count() % 2 for j in range(512)])
checks = [(0, mask << (3*i)) for i in range(3) for mask in (3, 6)]
checks += [(groups[i] | groups[i+1], 0) for i in range(2)]
errors = [(0, 0)]
for i in range(9):
    k = 1 << i
    errors.extend([(k, 0), (0, k), (k, k)])


def act(label, v):
    x, z = label
    signed = (1-2*parity[basis & z])[:, None]*v
    return signed[basis ^ x]


def syndrome(label):
    x, z = label
    return tuple(((x & a).bit_count()+(z & b).bit_count()) % 2
                 for b, a in checks)


def check_errors():
    reps = {}
    for error in errors:
        signs = syndrome(error)
        received = act(error, code)
        for bit, check in zip(signs, checks):
            np.testing.assert_allclose(act(check, received), (-1)**bit*received)
        if signs not in reps:
            reps[signs] = error
        np.testing.assert_allclose(received, act(reps[signs], code))
    # Two errors on an unprotected support can imitate a correctable error.
    pair, single = (3, 0), (4, 0)
    assert syndrome(pair) == syndrome(single)
    np.testing.assert_allclose(act(single, act(pair, code)), code @ Z)
    return len(reps)


def inheritance():
    count = 0
    for chosen in range(9):
        own = chosen//3
        others = [i for i in range(3) if i != own]
        for a, b, x, y in itertools.product(range(2), repeat=4):
            r, s = x ^ y, a ^ b
            base = groups[others[0]]*a + groups[others[1]]*b
            # Z in the two other groups, X in the two non-receiving leaves.
            keep = np.array([code[base], (-1)**r*code[base+groups[own]]])/2
            undo = (Z if s else I) @ H @ (Z if r else I)
            np.testing.assert_allclose(undo @ keep, I/4, atol=1e-15)
            count += 1
    return count


def run():
    syndromes = check_errors()
    assert syndromes == 22
    np.testing.assert_allclose(code.T @ code, I, atol=1e-15)
    return dict(round=2676, single_error_words=len(errors), syndromes=syndromes,
                local_probe_qubits=sum((x | z).bit_count() for x, z in checks),
                verified_inheritance_branches=inheritance(),
                receiving_messages=4, indistinguishable_double_error="logical Z")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(2676, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
