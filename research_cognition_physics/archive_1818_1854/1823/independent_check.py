"""Independent boundary channel test using the inherited singlet representation."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy
import numpy as np


HERE = Path(__file__).resolve().parent
LEGACY = HERE.parents[1] / "archive_1234_1280" / "1237" / "check.py"
TOL = 3e-11


def assert_close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL)


def contact_kraus(w, rotations, q):
    # Sector order is (4,6), with actual singlet multiplicities 2 and 5.
    source = np.zeros((14, 2), complex)
    source[[1, 3], [0, 1]] = 1
    target = np.zeros_like(source)
    target[4::2] = w
    jump = (np.eye(14) - source @ source.conj().T - target @ target.conj().T
            + source @ target.conj().T + target @ source.conj().T)
    assert_close(jump @ jump, np.eye(14))
    hb = np.array([4, 4, 6, 6, 6, 6, 6])
    energy = np.diag((hb[:, None] + np.array([0, 2])).ravel())
    assert_close(jump @ energy, energy @ jump)
    perm = np.zeros((len(rotations), 7, 7), complex)
    perm[:, :2, :2], perm[:, 2:, 2:] = np.eye(2), rotations
    channels = []
    for incoming, prob in enumerate((1-q, q)):
        for outgoing in range(2):
            channels.append(np.sqrt(float(prob)/len(perm)) * (perm @ jump[outgoing::2, incoming::2]))
    return np.concatenate(channels)


def superoperator(kraus):
    return np.einsum("tai,tbj->abij", kraus, kraus.conj(), optimize=True)


def apply(channel, joint):
    # Input order is boundary, untouched qubit. Only the boundary is acted upon.
    four_indices = joint.reshape(7, 2, 7, 2)
    return np.einsum("abij,irjs->arbs", channel, four_indices).reshape(14, 14)


def state_at(initial, step, q):
    rho_r = np.trace(initial.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    pi = F(2)*(1-q)/(2+3*q)
    rho4_weight = pi + (1-pi)*(F(3, 5)*(1-q))**step
    carry = (1-q)**step
    state = np.zeros((14, 14), complex)
    state[:4, :4] = float(carry)*initial + float(rho4_weight-carry)*np.kron(np.eye(2)/2, rho_r)
    state[4:, 4:] = float(1-rho4_weight)*np.kron(np.eye(5)/5, rho_r)
    return state


def trace_distance(a, b):
    return np.abs(np.linalg.eigvalsh(a-b)).sum()/2


def exact_error(q, k):
    pi6 = 5*q/(2+3*q)
    return (3*(1-q)**k + pi6*(F(3, 5)*(1-q))**k)/4


def run():
    old = runpy.run_path(str(LEGACY))
    _, w, rotations, _ = old["carrier"]()
    assert rotations.shape == (720, 5, 5)
    bell = np.array([1, 0, 0, 1])/np.sqrt(2)
    inputs = [np.outer(bell, bell)]
    rng = np.random.default_rng(1823)
    for _ in range(4):
        vectors = rng.normal(size=(4, 3)) + 1j*rng.normal(size=(4, 3))
        m = vectors @ vectors.conj().T
        inputs.append(m/m.trace())
    temperatures = (F(1, 4), F(2, 7), F(1, 2))
    replay_count = 0
    for q in temperatures:
        channel = superoperator(contact_kraus(w, rotations, q))
        assert_close(np.einsum("aaij->ij", channel), np.eye(7))
        pi4 = 2*(1-q)/(2+3*q)
        r_b = np.diag([float(pi4)/2]*2+[float(1-pi4)/5]*5)
        assert_close(np.einsum("abij,ij->ab", channel, r_b), r_b)
        for i, initial in enumerate(inputs):
            rho_r = np.trace(initial.reshape(2, 2, 2, 2), axis1=0, axis2=2)
            target = np.kron(r_b, rho_r)
            actual = state_at(initial, 0, q)
            for k in range(13):
                assert_close(actual, state_at(initial, k, q))
                distance = trace_distance(actual, target)
                bound = float(exact_error(q, k))
                assert distance < bound + TOL
                if i == 0:
                    assert_close(distance, bound)
                replay_count += 1
                actual = apply(channel, actual)
    q = F(2, 7)
    start = state_at(inputs[0], 0, q)
    target = np.kron(np.diag([.25]*2+[.1]*5), np.eye(2)/2)
    c0, c1 = [superoperator(contact_kraus(w, rotations, prob)) for prob in (0, 1)]
    cold, hot = start.copy(), start.copy()
    for _ in range(12):
        cold, hot = apply(c0, cold), apply(c1, hot)
        combined = float(1-q)*cold+float(q)*hot
        assert_close(trace_distance(combined, target), float(F(33, 56)))
    def contacts_for(error):
        k = 0
        while exact_error(q, k) > error:
            k += 1
        return k
    return dict(complete_joint_state_checks=replay_count,
                compatible_bath_probability=str(q), first_errors=[str(exact_error(q,k)) for k in range(4)],
                contacts_for_one_percent=contacts_for(F(1,100)),
                contacts_for_one_per_mille=contacts_for(F(1,1000)),
                correlated_bath_unchanging_Bell_error="33/56",
                common_bit_area_TV_floor="3/14", old_sector_dimensions=[2,5], original_permutations=len(rotations))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = HERE / "independent_results.json"
    result = run()
    if args.check:
        if result != json.loads(out.read_bytes()):
            raise ValueError("Independent recurrence or readout changed")
    else:
        with out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, indent=2)+"\n")
    print("1823 independent PASS", sha256(out.read_bytes()).hexdigest()[:12])
