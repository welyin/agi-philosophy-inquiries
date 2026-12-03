"""Finite dark-pair circuit using only the named positive-time exchange contacts."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def half(n, i, j):
    u = np.zeros(n)
    u[i], u[j] = 1, -1
    return np.eye(n) + (1j-1)*np.outer(u, u)/2


def circuit(n, edges):
    out = np.eye(n, dtype=complex)
    for i, j in edges:
        out = half(n, i, j) @ out
    return out


def dark_encoding(d):
    n = 4*d
    raw = np.eye(n, dtype=complex)[:, ::4]
    dark = np.zeros((n, d), dtype=complex)
    keep = np.zeros(n)
    edges = []
    for j in range(d):
        r, t, v, w = range(4*j, 4*j+4)
        dark[r, j], dark[w, j] = 1/np.sqrt(2), -1/np.sqrt(2)
        keep[[r, w]] = 1
        edges.extend([(r, t), (r, v), (t, w)])
    encoder = circuit(n, edges)
    success = np.diag(keep) @ encoder @ raw
    assert np.allclose(success, 1j*dark/np.sqrt(2))
    assert np.allclose(success.conj().T @ success, np.eye(d)/2)
    assert np.allclose(np.ones(n) @ dark, 0)
    flat_input = raw @ np.full(d, 1/np.sqrt(d))
    failure = (1-keep)*(encoder @ flat_input)
    assert np.isclose(np.linalg.norm(failure)**2, d/(n-2*d))
    assert np.allclose(failure[keep == 0], 1/(2*np.sqrt(d)))
    return raw, dark, encoder, np.diag(keep), edges


def swaps_for_line(pair):
    i, j = sorted(pair)
    before = [(k, k+1) for k in range(i, j-1) for _ in range(2)]
    return before + [(j-1,j)] + list(reversed(before))


def bell_equal(left, right, dark, copied=False):
    # Physical fine-address counting, finally bin the two retained addresses of each word.
    cols_l, cols_r = left @ dark, right @ dark
    same = np.zeros((8,8), dtype=bool)
    for block in ((0,3), (4,7)):
        same[np.ix_(block,block)] = True
    if copied:
        prob = sum(np.abs(np.outer(cols_l[:,j],cols_r[:,j]))**2 for j in range(2))/2
    else:
        prob = np.abs(cols_l @ cols_r.T)**2/2
    assert np.isclose(prob.sum(),1)
    return float(prob[same].sum())


def run():
    dark_encoding(1)
    dark_encoding(5)
    raw, dark, encoder, keep, encode = dark_encoding(2)
    phase = [(4,7)]
    mix = [(0,4),(3,7)]
    hadamard = phase + mix + phase
    H = np.array([[1,1],[1,-1]])/np.sqrt(2)
    S = np.diag([1,1j])
    assert np.allclose(circuit(8,phase) @ dark,dark @ S)
    assert np.allclose(circuit(8,hadamard) @ dark,np.exp(1j*np.pi/4)*dark @ H)
    inverse = [edge for edge in reversed(encode) for _ in range(3)]
    decode = circuit(8,inverse)
    assert np.allclose(decode,encoder.conj().T)
    whole = raw.conj().T @ decode @ circuit(8,phase) @ keep @ encoder @ raw
    assert np.allclose(whole, S/2)
    words = [phase+hadamard, 3*phase+hadamard]
    local = [circuit(8,w) for w in words]
    # Swapping in and out is included in the bill, with no negative-time primitive.
    line_counts = []
    for w in [encode, *words]:
        chain = [nearest for edge in w for nearest in swaps_for_line(edge)]
        assert np.allclose(circuit(8,chain), circuit(8,w))
        line_counts.append(len(chain))
    equal = [bell_equal(*local,dark),bell_equal(local[0],local[1].conj(),dark),
             bell_equal(*local,dark,copied=True)]
    assert np.allclose(equal,[1,0,0.5])
    # Check the common-coordinate obstruction and independent Lie-axis test.
    g1, g2 = half(3,0,1),half(3,1,2)
    anchor = np.ones(3)/np.sqrt(3)
    rotation = g1 @ g2.conj().T
    conjugate = g1 @ rotation @ g1.conj().T
    commutator_sq = np.linalg.norm(rotation @ conjugate-conjugate @ rotation)**2
    assert np.allclose(rotation @ anchor,anchor)
    assert np.isclose(np.trace(rotation)-1,0.5)
    assert np.isclose(np.linalg.det(rotation),1) and commutator_sq>0
    ready = Fraction(2,2**8)*Fraction(2,4)
    both = ready/4
    return {
        "three_rail_dark_trace": "1/2",
        "two_rotation_commutator_Frobenius_norm_squared": round(float(commutator_sq),10),
        "ready_rail_layout_per_logical_address": "input r; blanks t,v,w; keep r,w",
        "local_dark_encoding_success_and_sharp_upper_bound_four_rails_per_address": "1/2",
        "positive_contacts_two_address_local_encoder": len(encode),
        "positive_contacts_encode_phase_decode": len(encode)+len(phase)+len(inverse),
        "physical_occupation_success_for_returned_raw_relative_i_phase": "1/4",
        "original_material_pairs_per_batch": 10,
        "both_root_restored_and_raw_source_ready": str(ready),
        "both_dark_encoders_and_source_ready": str(both),
        "conditional_same_address_for_matched_reversed_copied": [round(v,12) for v in equal],
        "same_address_and_ready_per_batch": [str(both), "0", str(both/2)],
        "per_station_readout_contacts": list(map(len,words)),
        "addressable_contacts_double_encoder_and_two_readouts": sum(map(len,words))+2*len(encode),
        "line_layout_0_to_7_contacts_encoder_readout_low_readout_high": line_counts,
        "total_adjacent_contact_bound_double_encoder_and_readouts": 2*line_counts[0]+sum(line_counts[1:]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    dest = HERE/"independent_results.json"
    if args.check:
        if data != dest.read_bytes():
            raise SystemExit("2036 independent result differs")
    else:
        dest.write_bytes(data)
    print("2036 independent", hashlib.sha256(data).hexdigest()[:12])

