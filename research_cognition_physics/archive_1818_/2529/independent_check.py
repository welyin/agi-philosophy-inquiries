"""Return tests with phase on just one open path. All numbers are model predictions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def swap_matrices():
    shift = np.zeros((8, 8))
    mirror = np.zeros((8, 8))
    for col in range(8):
        first, second, third = ((col >> 2) & 1, (col >> 1) & 1, col & 1)
        shift[4 * third + 2 * first + second, col] = 1
        mirror[4 * first + 2 * third + second, col] = 1
    return shift, mirror


def eigenbasis():
    basis = np.zeros((2, 2, 8), complex)
    for multiplicity in range(2):
        for k, sign in enumerate((1, -1)):
            for r in range(3):
                word = (4 >> r) if multiplicity == 0 else (7 ^ (4 >> r))
                basis[multiplicity, k, word] = np.exp(2j * np.pi * r * sign / 3) / math.sqrt(3)
    return basis


def check_phase(phi):
    incoming = np.eye(8)
    d = np.diag(np.exp(1j * phi * np.array([(i >> 2) & 1 for i in range(8)])))
    shift, mirror = swap_matrices()
    circle, flip = (d @ op @ d.conj().T for op in (shift, mirror))
    identity = np.eye(8)
    assert np.linalg.norm(np.linalg.matrix_power(circle, 3) - identity) < 1e-12
    assert np.linalg.norm(flip @ flip - identity) < 1e-12
    assert np.linalg.norm(flip @ circle @ flip - circle.conj().T) < 1e-12

    tables = eigenbasis()
    # Only identical three-packet words occur at each of the four receivers.
    corrected = np.einsum("asx,xy->asy", tables.conj(), d.conj().T)
    amplitude = np.einsum("aix,bjx,ckx,dlx->abcdijkl", corrected, tables.conj(),
                          tables.conj(), tables.conj(), optimize=True) / math.sqrt(8)
    passed = float(np.vdot(amplitude, amplitude).real)
    output_density = np.zeros((4, 4), complex)
    for h1, h2 in ((0, 1), (1, 0)):
        partial = amplitude[..., h1, h2].reshape(-1, 4)
        output_density += partial.T @ partial.conj()
    both = float(np.trace(output_density).real)
    bell = np.array([0, 1, 1, 0]) / math.sqrt(2)
    fidelity = float((bell @ output_density @ bell).real / both)
    # Independently probe the open-path transposition between packets 0,1.
    transposition = shift @ mirror @ shift.T
    if transposition[2, 4] != 1:
        transposition = shift.T @ mirror @ shift
    assert transposition[2, 4] == 1
    probe = (incoming[4] + incoming[2]) / math.sqrt(2)
    expectation = float((probe @ d @ transposition @ d.conj().T @ probe).real)
    q = (1 - expectation) / 2
    direct = [passed, both, fidelity]
    predicted = [(27 - 4*q)/162, (9-4*q)/81, (9-8*q)/(9-4*q)]
    assert np.allclose(direct, predicted, rtol=0, atol=1e-13)
    if abs(phi-math.pi)<1e-10:
        eigvals = np.linalg.eigvalsh(output_density/both)
        assert eigvals[-1] > 1-1e-12
        amplitudes = np.linalg.eigh(output_density/both)[1][:,-1].reshape(2,2)
        assert abs(np.linalg.svd(amplitudes, compute_uv=False).sum()**2/2-.8)<1e-12
    return dict(four_pass=round(passed,12), both_helpers_and_four=round(both,12),
                opposite_given_four=round(both/passed,12),
                planned_bell_given_both=round(fidelity,12), open_swap_minus=round(q,12))


def run():
    phases = [("0",0), ("pi/3",math.pi/3), ("pi/2",math.pi/2), ("pi",math.pi)]
    n, alpha = 300, .05
    q_hi = 1-alpha**(1/n)
    return dict(phases={label:check_phase(phi) for label,phi in phases},
                zero_minus_300_one_sided_95=dict(q_upper=round(q_hi,12),
                    four_pass_lower=round((27-4*q_hi)/162,12),
                    planned_bell_lower=round((9-8*q_hi)/(9-4*q_hi),12)),
                best_bell_pi_even_after_two_local_rotations=.8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    serial = json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    out = HERE / "independent_results.json"
    if args.check:
        assert out.read_text(encoding="utf-8")==serial
    else:
        out.write_text(serial,encoding="utf-8")
    print(hashlib.sha256(serial.encode()).hexdigest()[:12])
