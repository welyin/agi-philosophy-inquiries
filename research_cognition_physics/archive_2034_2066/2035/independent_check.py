"""What address measurements and half exchanges see on an actual one-mark pair."""
import argparse
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(left, right):
    np.testing.assert_allclose(left, right, atol=2e-12, rtol=0)


def half_swap(size, first, second):
    perm = np.eye(size)
    perm[[first, second]] = perm[[second, first]]
    return ((1+1j)*np.eye(size) + (1-1j)*perm)/2


def tomography(size):
    ident = np.eye(size)
    uniform = np.ones(size)/np.sqrt(size)
    bright = np.outer(uniform, uniform)
    dark = (ident-bright)/(size-1)
    generators = {pair: half_swap(size, *pair) for pair in combinations(range(size), 2)}
    # Effects for fixed time-ordered words. Hermitian coordinates use real and
    # imaginary upper triangles; omitting factors of two preserves the ranks.
    upper = np.triu_indices(size, 1)

    def rows(unitary):
        effects = unitary.conj()[:, :, None]*unitary[:, None, :]
        close(effects @ uniform @ uniform, np.full(size, 1/size))
        return np.column_stack((effects.diagonal(axis1=1, axis2=2).real,
                                effects[:, upper[0], upper[1]].real,
                                effects[:, upper[0], upper[1]].imag))

    samples = [rows(ident)]
    samples.extend(rows(gate) for gate in generators.values())
    for pair, first in generators.items():
        for other, second in generators.items():
            if len(set(pair) & set(other)) == 1:
                samples.append(rows(second @ first))
    matrix = np.vstack(samples)
    rank = np.linalg.matrix_rank(matrix, tol=1e-9)
    assert rank == size**2-1

    phase = ident.astype(complex)
    phase[0, 0] = 1j
    reader = generators[0, 1] @ phase
    extra = np.outer(reader[0].conj(), reader[0])
    row = np.concatenate((extra.diagonal().real, extra[upper].real, extra[upper].imag))
    assert np.linalg.matrix_rank(np.vstack((matrix, row)), tol=1e-9) == size**2
    close(np.trace(extra @ bright), 0)
    close(np.trace(extra @ dark), 1/(size-1))
    return int(rank)


def remote_filter(size):
    control_size = 1 << (size-1).bit_length()
    shift = np.roll(np.eye(size), 1, axis=0)
    pair = np.eye(size)/np.sqrt(size)  # right site index labels the missing mark
    joint_kraus = sum(np.linalg.matrix_power(shift, k) for k in range(size))/control_size
    filtered = joint_kraus @ pair
    pass_probability = np.linalg.norm(filtered)**2
    close(pass_probability, size/control_size**2)
    bright = np.full((size, size), 1/size)
    close(filtered.T @ filtered.conj()/pass_probability, bright)
    for gate in (half_swap(size, 0, 1), shift @ half_swap(size, size-1, 0)):
        for remote in gate @ pair:
            close(abs(remote.sum())**2 / (size * np.vdot(remote, remote)), 1/size)
    return {"direct_address_remote_fidelity": str(Fraction(1, size)),
            "padded_coherent_comparison_given_one_mark": str(Fraction(size, control_size**2)),
            "including_one_mark_preparation": str(Fraction(size**2, 2**size * control_size**2)),
            "conditional_remote_fidelity_after_comparison": 1}


def analyze():
    registered = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2009" / "independent_check.py"))
    for sign in (0, 1):
        raw = registered["prepared_leaf_pairs"](sign)[0]
        sector = registered["block"](raw, 1)
        close(np.linalg.norm(sector)**2, 3/8)
        close(sector/sector[0, 0], np.eye(3))
    return {str(n): {"rank_through_two_half_swaps": tomography(n), **remote_filter(n)}
            for n in (2, 3, 4, 5, 7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(analyze(), indent=2) + "\n").encode("utf8")
    output = HERE / "independent_results.json"
    if args.check:
        if output.read_bytes() != data:
            raise SystemExit("Independent result changed")
    else:
        output.write_bytes(data)
    print("2035 independent", hashlib.sha256(data).hexdigest()[:12])
