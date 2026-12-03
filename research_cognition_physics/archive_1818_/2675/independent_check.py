"""Same-source and independent-source marks for a five-history phase process."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np


TABLE = [[0,1,2,0,2], [1,2,0,1,3], [0,3,1,3,2], [1,2,0,2,0], [2,0,1,3,1]]


def mark(word, separate):
    if separate:
        return (word[0]+2*word[1]) % 5
    if len(word) == 1:
        return (0, 1, 0, 1, 2)[word[0]]
    if len(word) == 2:
        return TABLE[word[0]][word[1]]
    return sum(word) % 5


def hint_decoder(n, separate=False):
    lookup = {}
    colors = set()
    for word in product(range(5), repeat=n):
        label = mark(word, separate)
        target = word if separate else sum(word) % 5
        colors.add(label)
        for hints in product(*[(x, (x+1) % 5) for x in word]):
            key = (label, hints)
            assert lookup.setdefault(key, target) == target
    return lookup, len(colors)


def check_inheritance(n):
    lookup, count = hint_decoder(n)
    # A normalized Bell state shared with the old spectator. Retain every
    # emission as an explicit descendant until the final inverse encoding.
    initial = np.eye(2, dtype=complex)/np.sqrt(2)
    omega = np.exp(2j*np.pi/5)
    sample = None
    for history in product(range(5), repeat=n):
        vector = initial.copy()
        for letter in history:
            next_vector = np.zeros((2*len(vector), 2), complex)
            for codeword, row in enumerate(vector):
                new_bit = codeword % 2
                next_vector[2*codeword+new_bit] = row*omega**(letter*new_bit)
            vector = next_vector
        # The first and last words are the only two with nonzero weight.
        assert np.linalg.norm(vector[1:-1]) == 0.
        for observed in product(*[(x, (x+1) % 5) for x in history]):
            angle_label = lookup[mark(history, False), observed]
            decoded = vector[[0, -1]].copy()
            decoded[1] *= omega**(-angle_label)
            assert np.linalg.norm(decoded - initial) < 1e-12
        sample = vector
    # Trace out the final descendant. The remaining accessible state
    # has only the two classical diagonal components on the logical support.
    inaccessible = sample.reshape(-1, 2, 2)[[0, -1]]
    reduced = np.einsum("iaj,kal->ijkl", inaccessible, inaccessible.conj()).reshape(4, 4)
    assert np.linalg.norm(reduced - np.diag([.5, 0., 0., .5])) < 1e-12
    return dict(rounds=n, histories=5**n, marks=count, decoder_entries=len(lookup),
                checked_branches=10**n, lost_descendant_bell_return=0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = [check_inheritance(n) for n in range(1, 5)]
    for row, expected in zip(rows, [3, 4, 5, 5]):
        assert row["marks"] == expected
    _, separate = hint_decoder(2, separate=True)
    assert separate == 5
    report = dict(same_source=rows, same_source_two_step_table=TABLE,
                  distinct_sources_two_steps_marks=separate)
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode("utf-8")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print("2675 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
