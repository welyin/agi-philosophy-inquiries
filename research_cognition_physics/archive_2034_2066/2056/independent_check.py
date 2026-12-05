"""One extra accepted four-leaf reference and local fixed-number detection."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / "2052/check.py"))
V = OLD["CODE"]
I3 = np.eye(3)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-11)


def pulse(i, j, angle):
    swap = OLD["swap_matrix"](i-1, j-1)
    return np.cos(angle)*np.eye(16) - 1j*np.sin(angle)*swap


def affinity(p):
    p = np.asarray(p)
    full = np.pad(p, (1, 1))
    walk = (np.pad(p, (0, 2)) + np.pad(p, (2, 0)))/2
    return float(np.sqrt(full*walk).sum())


def physical_effect(left, ref, i, j, phase):
    """Reconstruct the entire logical effect from an explicit one-message POVM."""
    parts = OLD["split"](left)
    resource = np.einsum("abk,k->ab", parts, ref)
    joint = [np.kron(parts[:, :, k], resource) for k in range(3)]
    left_n = np.array([k.bit_count() for k in range(16)])
    effect = np.zeros((3, 3), complex)
    block_lengths = []
    for number in range(5):
        keep = np.flatnonzero(left_n == number)
        columns = [state[keep] for state in joint]
        # The two pure sector amplitudes have disjoint signal-row and column labels.
        aa, bb = columns[i], columns[j]
        close(aa.conj().T @ bb, 0)
        close(aa @ bb.conj().T, 0)
        block_lengths.append([float(np.linalg.norm(aa)), float(np.linalg.norm(bb))])
        basis = []
        for matrix in (aa, bb):
            u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
            basis.extend(u[:, singular > 1e-10].T)
        if not basis:
            for r in range(3):
                for s in range(3):
                    effect[r, s] += np.vdot(columns[r], columns[s])/2
            continue
        complete, _ = np.linalg.qr(np.stack(basis, axis=1), mode="complete")
        length = len(complete)
        fourier = np.exp(2j*np.pi*np.outer(np.arange(length), np.arange(length))/length)/np.sqrt(length)
        for alice in (complete @ fourier).T:
            states = np.stack([alice.conj() @ matrix for matrix in columns], axis=1)
            x, y = states[:, i], phase*states[:, j]
            difference = np.outer(x, y.conj()) + np.outer(y, x.conj())
            values, vectors = np.linalg.eigh(difference)
            win = np.where(values > 1e-11, 1., np.where(values < -1e-11, 0., .5))
            plus = (vectors*win) @ vectors.conj().T
            # The measured total including Bob's signal and auxiliary is 4-number.
            other = np.flatnonzero(left_n != 4-number)
            close(states[other], 0)
            effect += states.conj().T @ plus @ states
    # Local products of leaf signs single out each named complementary pair.
    third = 3-i-j
    z_third = np.diag([1 if k == third else -1 for k in range(3)])
    z_i = np.diag([1 if k == i else -1 for k in range(3)])
    effect = (effect + z_third @ effect @ z_third)/2
    effect = (effect + I3 - z_i @ effect @ z_i)/2
    observable = np.outer(I3[:, j]*phase, I3[:, i])
    observable += observable.conj().T
    contrast = sum(x*y for x, y in block_lengths)
    close(effect, (I3 + contrast*observable)/2)
    return contrast


def receiver():
    device = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1823"/device["INPUTS"]["previous_boundary_code"]))
    w = device["embed_pairs"](spin)[1,4]
    u = device["contact"](w, math.pi/2)
    shell = np.diag([.5,.5,0,0,0,0,0])
    six = np.diag([0,0,1,1,1,1,1])
    for bit in range(2):
        final = u @ np.kron(shell, np.diag([1-bit, bit])) @ u.conj().T
        close(np.trace(final @ np.kron(six, np.eye(2))), bit)
        close(np.trace(final @ np.kron(np.eye(7), np.diag([0,1]))), 0)


def calculate():
    a, b, _ = V.T
    two_term = pulse(2,3,math.pi/4) @ a
    close(two_term, (a-1j*b)/np.sqrt(2))
    # The sum of the two commuting real swaps is 2 |A><A| on the code.
    phase_a = pulse(1,2,math.pi/4) @ pulse(3,4,math.pi/4)
    close(V.T @ phase_a @ V, np.diag([-1j,1,1]))
    close(1j*phase_a @ two_term, (a+b)/np.sqrt(2))
    three_term = pulse(3,4,math.pi/4) @ pulse(2,3,np.arccos(1/np.sqrt(3))) @ a
    close(np.abs(V.T @ three_term)**2, np.ones(3)/3)
    cut = [(0, i) for i in (1,2,3)]
    observed = []
    for realref in (two_term, three_term):
        ref = V.T @ realref
        for isolated in range(3):
            f = abs(ref[isolated])**2
            expected = (1+1/np.sqrt(2))*np.sqrt(max(0., f*(1-f)))
            for other in range(3):
                if other != isolated:
                    for phase in (1.+0j, 1j):
                        value = physical_effect(cut[isolated], ref, isolated, other, phase)
                        close(value, expected)
            observed.append(round(float(expected), 10))
    receiver()
    examples = {}
    for n in (1,2,4,8,16,32,64):
        idx = np.arange(n+1)
        theta = np.pi/(n+2)
        p4 = np.sin((idx+1)*theta)**4
        choices = {"uniform": np.ones(n+1), "quartic": p4,
                   "binomial": np.array([math.comb(n,k)/2**n for k in range(n+1)])}
        examples[str(n)] = {}
        for label, unscaled in choices.items():
            prob = unscaled/unscaled.sum()
            d = affinity(prob)
            assert 1-d + 1e-12 >= 8/(n+2)**4
            if label == "quartic":
                assert 1-d <= 108*theta**4
            examples[str(n)][label] = round(d, 10)
    d2 = (1+1/math.sqrt(2))/2
    d3 = (1+math.sqrt(2))/3
    return {"one_tree_contrasts_three_cuts_for_two_then_three_term_ref": observed,
            "verified_full_code_local_effects": 24, "N2_sharp_contrast": round(d2,10),
            "unknown_task_best_worst_contrast_one_tree":round(d3,10),
            "conditional_six_rates_A_B_AplusB_AminusB": [0.5,0.5,round((1+d2)/2,10),round((1-d2)/2,10)],
            "two_independent_roots_ready":0.25,
            "six_and_ready_per_pair_plus_minus":[round((1+d2)/8,10),round((1-d2)/8,10)],
            "contrast_vs_total_number": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes().replace(b"\r\n",b"\n") != output:
            raise SystemExit("material, reference, or receiver result differs")
    else:
        path.write_bytes(output)
    print("2056 charge reference", hashlib.sha256(output).hexdigest()[:12])
