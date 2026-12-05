"""Check a six-leg thermal target by integer spin contractions and actual parent fusions."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
CUTS = [(0, *indices) for indices in itertools.combinations(range(1, 6), 2)]
EPS = np.array([[0, 1], [-1, 0]])


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=4e-12)


def metric_and_dark_line():
    old = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1853/check.py"))
    m2, _, _, _, bright, dark, *_ = old["physical_basis"]()
    gap_y = 2 * math.sqrt(1 + m2)
    gap_x = 2 * math.sqrt(m2 + (1 + CFG["strain"]) ** -2)
    beta = math.log(2.5) / gap_y
    return bright, dark, math.exp(-beta * (gap_y-gap_x))


def four_shape(match):
    bits = itertools.product(range(2), repeat=4)
    return np.array([math.prod(EPS[v[i],v[j]] for i, j in match) for v in bits], int)


def insert_pair(column, pair):
    rest = [i for i in range(6) if i not in pair]
    old = column.reshape([2]*4)
    return np.array([old[tuple(bits[i] for i in rest)] * EPS[bits[pair[0]], bits[pair[1]]]
                     for bits in itertools.product(range(2), repeat=6)])


def exact_cut_certificates():
    bits6 = list(itertools.product(range(2), repeat=6))
    lines = []
    for cut in CUTS:
        row = []
        for bits in bits6:
            k = sum(bits[j] for j in cut)
            row.append(((-1)**k * (3 // math.comb(3,k))) if sum(bits) == 3 else 0)
        lines.append(row)
    lines = np.array(lines)
    # Each normalized line is lines[t]/6. Its projector has Gram (8 I + 1)/9.
    np.testing.assert_equal((lines @ lines.T)**2, (8*np.eye(10, dtype=int)+1)*144)
    columns = [four_shape(pairs) for pairs in (((0,1),(2,3)), ((0,2),(1,3)))]
    pairs = CFG["zero_based_bright_dark_pairs"]
    differences = [insert_pair(v,pairs[0])-insert_pair(v,pairs[1]) for v in columns]
    vector = next(v for v in differences if v @ v)
    dark_norm = int(vector @ vector)
    assert all(int(row @ row)*dark_norm == int(row @ vector)**2 for row in differences)
    overlaps = [Fraction(int(value)**2,36*dark_norm) for value in lines @ vector]
    # Hilbert-Schmidt projection coefficients from the inverse of the exact Gram matrix.
    coeffs = [(9*a-1)/8 for a in overlaps]
    assert sum(overlaps) == 2 and sum(a*b for a,b in zip(coeffs, overlaps)) == Fraction(1,2)
    gram = np.array(columns) @ np.array(columns).T
    adj = np.array([[gram[1,1],-gram[0,1]],[-gram[1,0],gram[0,0]]])
    for cut, overlap in zip(CUTS, overlaps):
        if overlap:
            continue
        order = cut + tuple(j for j in range(6) if j not in cut)
        d = vector.reshape([2]*6).transpose(order).reshape(8,8)
        amplitudes = np.array([[np.einsum("ai,ij,jb,ab", left.reshape(8,2),EPS,right.reshape(2,8),d)
                                for right in columns] for left in columns])
        reduction = amplitudes @ adj @ amplitudes.T
        assert reduction[0,0] > 0
        np.testing.assert_equal(reduction * gram[0,0], gram * reduction[0,0])
    return overlaps, coeffs


def parent_by_local_preparation(bell, attenuation):
    # Align the local axes of B with the measured Bell line of these two parents.
    singlet = EPS.ravel().astype(float)/math.sqrt(2)
    transport = (2*singlet.reshape(2,2).conj().T @ bell.reshape(2,2)).T
    close(transport.conj().T @ transport, np.eye(2))
    close(np.kron(np.eye(2), transport) @ singlet, bell)
    pauli = [np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    mixture = np.zeros((4,4), complex)
    for sigma in pauli:
        for sign in (-1, 1):
            one = (np.eye(2)+sign*sigma)/2
            mixture += np.kron(one, transport @ one @ transport.conj().T)/6
    prob = 3*attenuation/(4-attenuation)
    state = (1-prob)*np.eye(4)/4 + prob*mixture
    close(state, (np.eye(4)-attenuation*np.outer(bell, bell.conj()))/(4-attenuation))
    return state


def run():
    overlaps, coeffs = exact_cut_certificates()
    spin = runpy.run_path(str(HERE / CFG["singlets"]))
    four, six = (spin["singlet_basis"](n) for n in (4, 6))
    direct = runpy.run_path(str(HERE / CFG["fusion"]))["fusion_map"](four, six)
    bits = runpy.run_path(str(HERE / CFG["source_of_bits"]))["native_source"]()
    close([np.trace(k.conj().T @ k).real/2 for k in bits], [.5,.5])
    bright, pd, ratio = metric_and_dark_line()
    close(bright @ pd, 0)
    dark = np.linalg.eigh(pd)[1][:,-1]
    eye = np.eye(5)
    attenuation = 2*(1-ratio)
    assert 0 <= attenuation <= 1
    routed = np.zeros((5,5), complex)
    adapted = np.zeros_like(routed)
    quadrature = np.zeros_like(routed)
    for cut, overlap, coefficient in zip(CUTS, overlaps, coeffs):
        order = cut + tuple(i for i in range(6) if i not in cut)
        legs = (six @ direct).reshape([2]*6+[4])
        u = six.conj().T @ legs.transpose((*np.argsort(order),6)).reshape(64,4)
        q = eye-u @ u.conj().T
        close(np.trace(pd @ q).real, float(overlap))
        quadrature += float(coefficient)*q
        routed += (eye-q)/40
        if not overlap:
            bell = u.conj().T @ dark
            parent = parent_by_local_preparation(bell, attenuation)
            admitted = 1-attenuation/4
        else:
            parent = np.eye(4)/4
            admitted = 1.
        adapted += admitted * (u @ parent @ u.conj().T)/10
    close(routed, eye/5)
    keep = np.trace(adapted).real
    adapted /= keep
    target = (eye-(1-ratio)*pd)/(4+ratio)
    close(adapted, target)
    witness = pd-quadrature
    close(np.trace(witness @ witness).real, .5)
    signal = np.trace(witness @ target).real
    close(signal, -(1-ratio)/(2*(4+ratio)))
    return {"squared_overlaps": [str(x) for x in overlaps], "witness_coefficients": [str(x) for x in coeffs],
            "squared_residual": "1/2", "relative_dark_weight": round(ratio,10),
            "attenuation": round(attenuation,10), "common_axis_probability": round(3*attenuation/(4-attenuation),10),
            "preparation_admission": round(keep,10), "singlet_and_admission_given_44": round(keep/4,10),
            "target_dark_probability": round(ratio/(4+ratio),10), "witness_on_target": round(signal,10),
            "per_probability_error_for_disjoint_windows": round(abs(signal)/6,10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    dest = HERE / "results.json"
    if parser.parse_args().check:
        assert data == json.loads(dest.read_bytes())
        print("1857 PASS", hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
    else:
        dest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
