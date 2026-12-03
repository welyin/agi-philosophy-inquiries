"""Check exact invariant extraction and a pulse/flag implementation on the physical spins."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import comb, pi, sqrt
from pathlib import Path
import argparse
import json

import numpy as np


HERE = Path(__file__).resolve().parent
F = Fraction


def complement(word):
    return "".join("1" if bit == "0" else "0" for bit in word)


def weights(k):
    return [F(comb(2*k, k-j) - (comb(2*k, k-j-1) if j < k else 0),
              comb(2*k, k)) for j in range(k+1)]


def coupled_paths(word):
    # Append one physical spin at a time. Each prefix specifies a multiplicity path.
    paths = {(): 1.0}
    m2 = 0
    for bit in word:
        sign = 1 if bit == "1" else -1
        updated = {}
        for path, amp in paths.items():
            j2 = path[-1] if path else 0
            z = sign*m2
            updated[path+(j2+1,)] = amp*sqrt((j2+z+2)/(2*(j2+1)))
            if j2 > z:
                updated[path+(j2-1,)] = -sign*amp*sqrt((j2-z)/(2*(j2+1)))
        paths = updated
        m2 += sign
    assert m2 == 0
    return paths


def gram_from_spins(word, ref, c):
    original = weights(len(word)//2)
    left = coupled_paths(word + ref)
    right = coupled_paths(complement(word) + ref)
    blocks = defaultdict(list)
    for path in left.keys() | right.keys():
        old_j = path[len(word)-1]//2
        scale = sqrt(float(c[old_j]/(2*original[old_j])))
        a, b = left.get(path, 0), right.get(path, 0)
        blocks[path[-1]//2].append([scale*(a+b), scale*(a-b)])
    return {j: np.array(rows) for j, rows in blocks.items()}


def scope(name, word, ref, c, previous):
    blocks = gram_from_spins(word, ref, c)
    limits, ledger = [], []
    for t in range(len(c)+1):
        same = c[t] if t < len(c) else F(0)
        other = c[t-1]*F(t, 2*t-1) if 0 < t <= len(c) else F(0)
        if t+1 < len(c):
            other += c[t+1]*F(t+1, 2*t+3)
        x = [same, other] if t % 2 == 0 else [other, same]
        rows = blocks.get(t, np.zeros((0, 2)))
        gram = rows.T @ rows
        np.testing.assert_allclose(gram, np.diag([float(z) for z in x]), atol=3e-11)
        limit = min(x) if t <= 3 else F(0)
        if limit:
            # Two rows of the contraction in normalized multiplicity input coordinates.
            filt = sqrt(float(limit))*np.diag([1/float(z) for z in x]) @ rows.T
            np.testing.assert_allclose(filt @ rows, sqrt(float(limit))*np.eye(2), atol=3e-11)
            assert np.linalg.eigvalsh(filt @ filt.T)[-1] < 1.+3e-11
        limits.append(limit)
        ledger.append([t, str(x[0]), str(x[1]), str(limit)])
    assert all(sum(F(row[k]) for row in ledger) == 1 for k in (1, 2))
    free = sum(limits)
    returned = 2*min(limits[:2])
    return {"contract": name, "sector_columns_T_evenCat_oddCat_accepted": ledger,
            "source_rate": str(previous), "free_garbage_conditional": str(free),
            "free_garbage_per_loaded_16_and_ref": str(previous*free),
            "returned_ref_and_specified_singlets_conditional": str(returned),
            "returned_ref_and_specified_singlets_per_loaded_16_and_ref": str(previous*returned)}


def swap4(a, b):
    out = np.zeros((16, 16))
    for i in range(16):
        bits = list(format(i, "04b"))
        bits[a], bits[b] = bits[b], bits[a]
        out[int("".join(bits), 2), i] = 1.
    return out


def local_hardware(word, ref):
    basis = np.eye(4)
    sing = (basis[1]-basis[2])/sqrt(2)
    trip = (basis[1]+basis[2])/sqrt(2)
    logical = np.column_stack((np.kron(sing, sing),
                              (np.kron(basis[0], basis[3])-np.kron(trip, trip)
                               +np.kron(basis[3], basis[0]))/sqrt(3)))
    p0 = logical @ logical.T
    p = logical.T @ swap4(0, 1) @ logical
    q = logical.T @ swap4(1, 2) @ logical
    correction = (q+p/2)/(sqrt(3)/2)
    np.testing.assert_allclose(np.abs(correction), [[0, 1], [1, 0]], atol=1.e-14)
    pulse = -1j*correction  # exp[-i*pi/sqrt(3)*(Q+P/2)] on the code
    atten = (np.eye(2)+p)/2 + (np.eye(2)-p)/(2*sqrt(3))
    words = [word, complement(word)]
    pair = {s: basis[int(s, 2)] for s in ("01", "10")}
    reorder = np.eye(4)[[0, 2, 1, 3]]
    # Registered axial measurement on a sacrificial pair already separated from the input.
    for known in (sing, trip):
        for first in (0, 1):
            kept = np.diag([int(i//2 == first) for i in range(4)]) @ known
            assert abs(kept @ kept - .5) < 1.e-14
            ordered = kept if first == int(ref[0]) else reorder @ kept
            np.testing.assert_allclose(2*np.outer(ordered, ordered),
                                       np.outer(pair[ref], pair[ref]), atol=1.e-14)
    a, b = (sqrt(3)+1)/(2*sqrt(2)), (sqrt(3)-1)/(2*sqrt(2))
    reference_star = (sing+sqrt(3)*trip)/2
    for sign, known in ((-1, sing), (1, trip)):
        axial = np.diag([1, 1, -1, -1]) if sign == -1 else np.eye(4)
        for outcome, (x, y) in enumerate(((a, b), (b, a))):
            weak = np.kron(np.diag([x, y]), np.eye(2)) @ axial @ known
            ordered = weak if outcome == 0 else reorder @ weak
            np.testing.assert_allclose(sqrt(2)*ordered, reference_star, atol=1.e-14)
    four = np.column_stack([np.kron(sing, reference_star),
                            np.kron(trip, reference_star)])
    np.testing.assert_allclose(logical.T @ p0 @ four,
                               np.diag([.5, -.5]), atol=1.e-14)
    bell = np.array([1., 0., 0., 1.])/sqrt(2)
    targets = None
    for orientation in (ref, complement(ref)):
        refstate = pair[orientation]
        for receipt in range(8):
            flags = [int(k) for k in format(receipt, "03b")]
            raw = []
            for w in words:
                overlaps = [(sing if b else trip) @ pair[w[2*i:2*i+2]]
                            for i, b in enumerate(flags)]
                raw.append(np.prod(overlaps)*np.kron(pair[w[-2:]], refstate))
            raw = np.column_stack(raw)
            np.testing.assert_allclose(raw.T @ raw, np.eye(2)/8, atol=1.e-14)
            k = atten @ logical.T @ p0 @ raw
            if sum(flags) % 2:
                k = pulse @ k
            np.testing.assert_allclose(k.conj().T @ k, np.eye(2)/48, atol=1.e-14)
            if targets is None:
                targets = sqrt(48)*k
            returned = sqrt(48)*targets.conj().T @ k
            expected = np.eye(2) if orientation == ref else np.array([[0, 1], [1, 0]])
            phase = np.vdot(expected, returned)/2
            np.testing.assert_allclose(returned, phase*expected, atol=1.e-14)
            assert abs(abs(phase)-1) < 1.e-14
            overlap = abs(bell @ np.kron(returned, np.eye(2)) @ bell)**2
            assert abs(overlap-(orientation == ref)) < 1.e-13
    return {"complete_even_and_odd_receipts": 8,
            "local_axial_outcomes_for_each_sacrificed_pair": ["1/2", "1/2"],
            "per_specific_three_pair_receipt_axial_bit_and_accept": "1/96",
            "per_specific_receipt_and_accept": "1/48",
            "all_receipts_sum": "1/6", "correction_pulse_g_time_over_hbar_over_pi": "1/sqrt(3)",
            "adjustable_axial_reader_per_receipt_axial_bit_and_accept": "1/64",
            "adjustable_axial_reader_all_receipts_sum": "1/4",
            "post_accept_Bell_for_right_and_wrong_orientation": [1, 0]}


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    v = cfg["four_leaf_word"]
    full = "".join(v if bit == 0 else complement(v) for bit in cfg["source_blocks"])
    word, ref = full[8:], cfg["registered_reference_word"]
    assert len(full) == 16 and cfg["output_logic_spins"] == 4 and cfg["exported_singlet_pairs"] == 4
    assert cfg["reference_is_independent_of_business_and_partner"] and ref in ("01", "10")
    source = weights(8)
    fixed = weights(4)
    recoded = [source[j]/(2*sum(source[j%2:5:2])) for j in range(5)]
    pre, rec = F(cfg["source_success_fixed"]), F(cfg["source_success_recoded"])
    cases = [scope("fixed_8", word, ref, fixed, pre),
             scope("recoded_8", word, ref, recoded, rec),
             scope("direct_16", full, ref, source, F(1))]
    local = local_hardware(word, ref)
    error = F(cfg["orientation_error_challenge"])
    return {"cases": cases, "local_hardware": local, "loaded_source_and_directed_ref": {
        "previous_fixed_plus_explicit": str(pre/6),
        "same_source_weak_axial_fixed_16": str(pre/4),
        "same_source_weak_axial_pairwise_16": str(F(cfg["baseline_pairwise_source_success"])/4),
        "previous_pairwise_plus_explicit": str(F(cfg["baseline_pairwise_source_success"])/6),
        "if_three_extra_specified_singlets_and_previous_fixed": str(pre/48)},
        "sign_challenge": {"wrong_order_probability": str(error), "accepted_Bell": str(1-error),
                           "aligned_and_accepted_Bell_per_loaded_trial": str(pre*(1-error)/6),
                           "unknown_fair_orientation_Bell_max": "1/2"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checked = parser.parse_args().check
    data = (json.dumps(run(), indent=2) + "\n").encode()
    result = HERE/"results.json"
    if checked:
        if data != result.read_bytes():
            raise SystemExit("2276 results differ")
    else:
        result.write_bytes(data)
    print("2276", sha256(data).hexdigest()[:12])

