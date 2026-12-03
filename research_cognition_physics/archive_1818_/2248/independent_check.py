"""Count charge-blind, energy-conserving discrimination on two physical four-spin blocks."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(2)
N = np.diag([0.0, 1.0])
TOTAL = np.kron(N, EYE) + np.kron(EYE, N)
MID = np.diag([0, 1, 1, 0])


def swap_slots(left, right):
    matrix = np.zeros((16, 16))
    for index in range(16):
        bits = list(f"{index:04b}")
        bits[left], bits[right] = bits[right], bits[left]
        matrix[int("".join(bits), 2), index] = 1
    return matrix


def specimen():
    q, p = swap_slots(1, 2), swap_slots(0, 1)
    spin_squared = sum(swap_slots(i, j) for i, j in itertools.combinations(range(4), 2))
    eye = np.eye(16)
    singlet = (spin_squared - 2*eye) @ (spin_squared - 6*eye) / 12
    first = singlet[:, 0b0110]
    supply = np.vdot(first, first).real
    ground = first / math.sqrt(supply)
    excited = (eye-q) @ p @ ground / 2
    excited /= np.linalg.norm(excited)
    basis = np.column_stack((ground, excited))
    assert np.allclose(basis.T @ q @ basis, np.diag([1, -1]))
    return basis.T @ p @ basis, supply


def binary_success(p, excited_prob, coherence):
    reference = np.array([[1-excited_prob, coherence],
                          [np.conj(coherence), excited_prob]])
    assert np.linalg.eigvalsh(reference).min() >= -1e-12
    difference = np.kron(p, reference)
    sectors = np.diag(TOTAL)
    difference = np.where(sectors[:, None] == sectors[None, :], difference, 0)
    distance = sum(abs(np.linalg.eigvalsh(difference))) / 2
    z, x = p[0, 0], p[0, 1]
    exact = (abs(z) + math.sqrt(z*z + 4*x*x*abs(coherence)**2)) / 2
    assert math.isclose(distance, exact, abs_tol=1e-12)
    return (1+distance)/2


def channel(rho, gamma, ground_rate=1.0, excited_rate=1.0):
    state = np.array(rho, dtype=complex, copy=True)
    state[0, 1] *= gamma
    state[1, 0] *= np.conj(gamma)
    state[0, 0] *= ground_rate
    state[1, 1] *= excited_rate
    return state


def fixed_reader(p):
    readout = np.diag([-1.0, 1.0, -1.0, 1.0])
    angle = math.atan2(p[0, 1], p[0, 0]) / 2
    rot = np.eye(4)
    rot[1:3, 1:3] = [[math.cos(angle), math.sin(angle)],
                       [-math.sin(angle), math.cos(angle)]]
    obs = rot.T @ readout @ rot
    assert np.allclose(obs[1:3, 1:3], p)
    assert np.allclose(TOTAL @ rot, rot @ TOTAL)
    exchange = MID @ np.kron(p, p) @ MID
    assert math.isclose(exchange[1, 2], .75, abs_tol=1e-12)
    assert np.allclose(exchange[1:3, 1:3], [[-.25, .75], [.75, -.25]])
    return obs, rot


def click_contrast(p, obs, gamma, c, ground_rate=1.0, excited_rate=1.0):
    reference = np.array([[.5,c],[np.conj(c),.5]])
    arms = []
    for sign in (1, -1):
        target = channel((EYE+sign*p)/2, gamma, ground_rate, excited_rate)
        arms.append(np.trace(obs @ np.kron(target, reference)).real)
    score = (arms[0]-arms[1])/2
    expected = 3/8*(ground_rate+excited_rate)/2 + 3/4*(gamma*np.conj(c)).real
    assert math.isclose(score, expected, abs_tol=1e-11)
    return score


def clean(value):
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value, list):
        return list(map(clean, value))
    return round(float(value), 10) + 0.0


def run():
    p, tree_supply = specimen()
    assert np.allclose(p, [[-.5,math.sqrt(.75)],[math.sqrt(.75),.5]])
    obs, rot = fixed_reader(p)
    cases = {str(coherence): binary_success(p, .5, coherence)
             for coherence in (0, .15, .35, .5)}
    for b in (.1,.23,.5,.89):
        binary_success(p, b, .3j * math.sqrt(b*(1-b)))
    assert math.isclose(cases['0.5'], .875) and math.isclose(cases['0'], .75)
    # No settlement record distinguishes phase damping from a pure diagonal phase.
    shift = np.eye(5, k=2)
    neutral = np.kron(N, np.eye(5)) + np.kron(EYE,np.diag(range(5)))
    charged = neutral + 2*np.eye(10)
    for sign in (1, -1):
        transfer = np.kron(np.diag([np.exp(sign*1j*math.pi/3),1]), shift)
        assert np.allclose(charged @ transfer, transfer @ neutral)
        assert np.allclose(transfer.conj().T @ transfer, np.kron(EYE,shift.T @ shift))
    gamma = .6*np.exp(1j*math.pi/3)
    scores = [click_contrast(p, obs, gamma, c) for c in (.5, -.5, .5j, -.5j)]
    blank = [click_contrast(p, obs, 1, c) for c in (.5, -.5)]
    scale = blank[0] - blank[1]
    re, im = (scores[0]-scores[1])/scale, (scores[2]-scores[3])/scale
    psi = np.array([0,1,1,0])/math.sqrt(2)
    joint = np.outer(psi,psi).astype(complex)
    joint[1,2] *= gamma
    joint[2,1] *= np.conj(gamma)
    bell = np.vdot(psi, joint @ psi).real
    assert math.isclose(bell,(1+re)/2) and math.isclose(abs(gamma), abs(re+1j*im))
    rho_before = np.kron(EYE/2,np.ones((2,2))/2)
    # Both energies are actually read. Discard the labels after the rotation.
    diag = np.diag(rot @ rho_before @ rot.T).reshape(2,2)
    assert np.allclose(diag.sum(axis=0), [.5,.5])
    err = .01
    diff = scores[0]-scores[1]
    fidelity_interval = [(1+(diff-2*err)/(scale+2*err))/2,
                         (1+(diff+2*err)/(scale-2*err))/2]
    a, b = .9, .7
    weak = [click_contrast(p, obs, gamma, c, a, b) for c in (.5,-.5)]
    kraus = [np.diag([math.sqrt(a), gamma.conjugate()/math.sqrt(a)]),
             np.diag([0, math.sqrt(b-abs(gamma)**2/a)])]
    trial = np.outer(psi,psi)
    measured = sum(np.kron(k,EYE) @ trial @ np.kron(k,EYE).conj().T for k in kraus)
    recovered = (weak[0]-weak[1])/scale
    good = ((a+b)+2*recovered)/4
    arrival = np.trace(measured).real
    assert math.isclose(good,np.vdot(psi,measured@psi).real,abs_tol=1e-12)
    assert math.isclose(arrival,(a+b)/2,abs_tol=1e-12)
    return clean({
        "one_supplied_eight_leaf_tree_first_block_probability":tree_supply,
        "two_independently_supplied_trees_both_blocks_probability":tree_supply**2,
        "optimal_equal_prior_success_by_abs_coherence_balanced_reference":cases,
        "remaining_reference_after_fair_inputs_and_energy_readout":{
            "mean_energy_in_J":diag.sum(axis=0)[1],"coherence":0,
            "next_optimal_success":cases["0"]},
        "fixed_reader_contrasts_real_plus_minus_imag_plus_minus": scores,
        "idle_real_plus_minus":blank, "held_out_anticorrelated_Bell_overlap":bell,
        "optimal_overlap_after_calibrated_phase_correction":(1+abs(gamma))/2,
        "per_contrast_absolute_error":err, "Bell_interval_at_that_error":fidelity_interval,
        "complete_dephasing_same_charge_and_populations_Bell":.5,
        "identity_same_charge_and_populations_Bell":1,
        "counterexample_state_dependent_arrival":{
            "rates_ground_excited":[a,b],"signed_raw_scores":weak,
            "fair_Bell_arrival":arrival,"arrival_and_Bell":good,
            "conditional_Bell":good/arrival}
    })


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    encoded=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        if target.read_bytes()!=encoded:
            raise SystemExit("2248 independent mismatch")
    else:
        target.write_bytes(encoded)
    print("2248 independent",hashlib.sha256(encoded).hexdigest()[:12])
