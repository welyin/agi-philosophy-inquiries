"""Exercise physical slot exchanges on signed address words before projecting back."""

import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from order import verify_order


ROOT = Path(__file__).resolve().parent


def sign(word):
    return (-1) ** sum(a > b for a, b in itertools.combinations(word, 2))


def encoded_word(color_count, weak_occupation, probe):
    ordered = list(range(color_count)) + list(weak_occupation)
    scale = 1 / math.sqrt(math.factorial(len(ordered)))
    return {(probe,) + word: sign(word) * scale for word in itertools.permutations(ordered)}


def microscopic_action(state, bare, direct_pair, exchanged_pair, four_body):
    """One B spin exchange, AB contact (also with spatial slot transposition), AAB correction."""
    out = defaultdict(float)
    for key, amplitude in state.items():
        probe, word = key[0], key[1:]
        for j, label in enumerate(word):
            if label < 3:
                continue
            transferred = list(word)
            transferred[j] = probe
            basis = (label,) + tuple(transferred)
            out[basis] += bare * amplitude / 2
            for i, color in enumerate(word):
                if color >= 3:
                    continue
                out[basis] += direct_pair * amplitude / 2
                shuffled = list(transferred)
                shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
                out[(label,) + tuple(shuffled)] += exchanged_pair * amplitude / 2
                for h in range(i):
                    if word[h] < 3:
                        out[basis] += four_body * amplitude / 2
    return out


def compressed_action(color_count, weak_occupations, coeffs):
    code = [encoded_word(color_count, weak, probe) for probe in (3, 4) for weak in weak_occupations]
    projected = np.zeros((len(code), len(code)))
    for j, column in enumerate(code):
        acted = microscopic_action(column, *coeffs)
        for i, bra in enumerate(code):
            projected[i, j] = sum(bra[key] * acted.get(key, 0) for key in bra)
        remainder = defaultdict(float, acted)
        for i, bra in enumerate(code):
            for key, value in bra.items():
                remainder[key] -= value * projected[i, j]
        assert sum(abs(value)**2 for value in remainder.values()) < 1e-23
    return projected


def charge_readout(phase):
    """An arbitrary identical spin basis is valid for the two compensated pairs."""
    flip = np.eye(4).reshape(2, 2, 4).transpose(1, 0, 2).reshape(4, 4)
    identity = np.eye(4)
    unitary = math.cos(phase / 2) * identity - 1j * math.sin(phase / 2) * flip
    bell = np.eye(2) / math.sqrt(2)
    initial = np.einsum("ij,kl->ikjl", bell, bell)
    final = (unitary @ initial.reshape(4, 4)).reshape(2, 2, 2, 2)
    stay = np.linalg.norm(np.einsum("ac,abcd->bd", bell, final)) ** 2
    migrate = np.linalg.norm(np.einsum("bc,abcd->ad", bell, final)) ** 2
    triplet = (identity + flip) / 2
    rotated = (identity + (1j - 1) * triplet) @ final.reshape(4, 4)
    raw = [abs(np.vdot(initial.ravel(), final.ravel())) ** 2,
           abs(np.vdot(initial.ravel(), rotated.ravel())) ** 2, stay, migrate]
    transfer = math.sin(phase / 2) ** 2
    assert np.allclose(raw, [(5 + 3 * math.cos(phase)) / 8, (5 + 3 * math.sin(phase)) / 8,
                             1 - 3 * transfer / 4, 1 / 4 + 3 * transfer / 4])
    return {k: round(float(v), 12) for k, v in zip(
        ("double_return", "quadrature_return", "probe_with_own_partner", "target_with_probe_partner"),
        raw)}


def run(spec):
    assert spec["time_over_hbar"] == 1
    bare, increment, transposed, extra = [Fraction(spec[key]) for key in (
        "bare_phase_in_pi", "one_color_spectator_net_increment_in_pi",
        "pair_permutation_term_in_pi", "extra_two_color_spectators_in_pi")]
    direct = increment + transposed
    a, b = map(Fraction, (spec["per_address_A"], spec["per_address_B"]))
    parent = json.loads((ROOT.parent / "2623" / "results.json").read_text(encoding="utf-8"))
    rate = Fraction(parent["coherent_one_flag_rate_from_six_good_pairs"])
    assert [Fraction(w) / rate for w in parent["coherent_branch_weights_per_basis_before_normalization"]] == [a]*3 + [b]*2
    res = {}
    flip = np.eye(4).reshape(2, 2, 4).transpose(1, 0, 2).reshape(4, 4)
    for m in range(4):
        expected = bare + m * increment
        alternative = expected + math.comb(m, 2) * extra
        for four, answer in ((0, expected), (extra, alternative)):
            coeffs = tuple(map(float, (bare, direct, transposed, four)))
            weak = compressed_action(m, [(3,), (4,)], coeffs)
            assert np.allclose(weak, float(answer) * flip / 2)
            scalar = compressed_action(m, [(3, 4)], coeffs)
            assert np.allclose(scalar, scalar[0, 0] * np.eye(2))
            if m > 0:
                dark = compressed_action(m, [()], coeffs)
                assert np.allclose(dark, 0)
        target_rate = math.comb(3, m) * 2 * a**m * b
        res[str(m)] = {"gap_time_in_pi": str(expected), "alternative_in_pi": str(alternative),
                       "target_and_probe_joint_preparation": str(2*b*target_rate),
                       "standard_contact": charge_readout(float(expected) * math.pi),
                       "extra_contact": charge_readout(float(alternative) * math.pi)}
    return {"by_color_count": res, "finite_contact_order": verify_order()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    path = ROOT / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
