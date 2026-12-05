"""Reversible coarse count, fixed exchange on its material flag, and an energy witness."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(4)
WORDS = list(product((-1, 1), repeat=2))
TARGET = np.array([1, 1j, 1j, 1])


def close(first, second):
    np.testing.assert_allclose(first, second, atol=2e-12, rtol=0)


def build_flag():
    old = runpy.run_path(str(HERE.parent/"2036"/"independent_check.py"))
    raw, dark, encoder, keep, _ = old["dark_encoding"](1)
    zero = dark[:, 0]
    close(keep @ encoder @ raw[:, 0], 1j*zero/np.sqrt(2))
    # Empty tracks 1,2 of the same accepted bank become the other dark pair.
    one = (EYE[:, 1]-EYE[:, 2])/np.sqrt(2)
    flip = EYE[:, [1, 0, 3, 2]]
    phase = old["half"](4, 1, 2)
    close(flip @ zero, one)
    close(flip @ one, zero)
    close(phase @ zero, zero)
    close(phase @ one, 1j*one)
    return zero, flip, phase


def analyze():
    transfer = runpy.run_path(str(HERE.parent/"../archive_2001_2033/2008"/"check.py"))["next_state"]
    zero, flip, phase = build_flag()
    level_weight = [Fraction(x, 121) for x in (81, 27, 9, 3, 1)]
    examples = {}
    all_bits = {}
    scalar = 0
    for field in range(-5, 6):
        num_open = [Fraction(0)]*3
        fidelity = Fraction(0)
        for level, weight in enumerate(level_weight):
            moved = []
            for low, high in WORDS:
                before = (low, high, field, level)
                after = transfer("C", before, 4, lambda _: True)
                assert transfer("C", after, 4, lambda _: True) == before
                _, new_high, new_field, new_level = after
                motion = high != new_high
                high_count = 1+(new_high-high)//2
                old_energy_index = level+field**2//4
                new_energy_index = new_level+new_field**2//4
                assert (old_energy_index-new_energy_index) == high_count-1
                from_energy = (old_energy_index ^ new_energy_index) & 1
                assert ((high_count % 2 == 0) == bool(from_energy) == motion)
                bit_gate = flip if motion else EYE
                close(bit_gate @ phase @ bit_gate @ zero, (1j**motion)*zero)
                moved.append(motion)
                scalar += 1
            all_bits[field, level] = moved
            count = sum(moved)
            num_open[count] += weight
            amplitude = np.vdot(TARGET, (1j)**np.array(moved))/4
            fraction = [Fraction(1, 2), Fraction(5, 8), Fraction(1)][count]
            close(abs(amplitude)**2, float(fraction))
            fidelity += weight*fraction
        if field in (-3, -1, 0, 1):
            reverse_response = sum(weight*int(all_bits[field, level][1])
                                   for level, weight in enumerate(level_weight))
            examples[str(field)] = {"0_1_2_directions": list(map(str, num_open)),
                                     "Choi_fidelity_with_unread_thermal_ladder": str(fidelity),
                                     "Y_after_parallel_plus_reverse_input": str(reverse_response)}
    assert all_bits[1, 3] == [False, True, True, False]
    assert all_bits[1, 2] == [False, True, False, False]

    # Unknown relative input on a parallel and the positive forward word.
    # Energy reference and ladder form a single degenerate logical pair:
    # |j,m> = |2,1>, |3,0>. Build output from the actual transition table.
    state = np.array([[1j**all_bits[1, j][word] for j in (2, 3)] for word in (0, 2)])/2
    data = state @ state.conj().T
    bank = state.T @ state.conj()
    live = np.outer(state.flatten(), state.flatten().conj())
    unpaired = np.kron(data, bank)
    close(live.reshape(2,2,2,2).trace(axis1=0, axis2=2), bank)
    close(unpaired.reshape(2,2,2,2).trace(axis1=1, axis2=3), data)
    z, y = np.diag([1,-1]), np.array([[0,-1j],[1j,0]])
    probe = np.kron(z, y)
    close(np.trace(live @ probe), -0.5)
    close(np.trace(unpaired @ probe), 0)
    close(np.diag(live), np.diag(unpaired))
    partial = live.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    close(np.linalg.eigvalsh(partial)[0], -np.sqrt(2)/4)
    return {"checked_physical_columns":scalar, "dark_flag_initial_source_given_one_known_rail":"1/2",
            "thermal_examples":examples, "qualified_noncentral_example":{"field":1, "level":3},
            "coherent_shared_energy_witness_Z_data_Y_bank":[-0.5,0],
            "smallest_partial_transpose_eigenvalue":round(-np.sqrt(2)/4,12)}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(analyze(), indent=2)+"\n").encode()
    out = HERE/"independent_results.json"
    if args.check:
        if out.read_bytes()!=data:
            raise SystemExit("Round 2039 independent test changed")
    else:
        out.write_bytes(data)
    print("2039 independent", sha256(data).hexdigest()[:12])
