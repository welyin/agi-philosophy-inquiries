"""Audit the registered three-tooth reader by an operator identity on both bodies."""
import argparse
import hashlib
import json
from math import cos, exp, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
L = 3


def number(value):
    return round(float(value), 11) or 0.


def effect(operator, head, offset, sign):
    # Input and output mechanics use the same physical teeth; the translated
    # read head acts only on the internal pointer at the registered address.
    index = [(offset+sign*(a-b)) % L for a in range(L) for b in range(L)]
    page = head[index]
    return operator * (page.conj() @ page.T)


def averaged_heat(h, head):
    responses = [effect(h,head,r,s) for r in range(L) for s in (+1,-1)]
    return sum(responses)/len(responses)-h


def relative_state(pairs):
    vector = np.zeros(L*L, dtype=complex)
    for d, amplitude in pairs:
        for b in range(L):
            vector[L*((d+b)%L)+b] += amplitude/sqrt(L)
    assert abs(np.vdot(vector,vector)-1) < 1e-12
    return vector


def mean(vector, operator):
    return np.vdot(vector,operator@vector).real


def run():
    src = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert src["ring_sites"]==L and src["read_positions"]==[0,1]
    j_a,j_b = src["one_hopping_over_K"], src["other_hopping_over_K"]
    identity = np.eye(L)
    shift = np.roll(identity,1,axis=0)
    kinetic = 2*identity-shift-shift.T
    h = j_a*np.kron(kinetic,identity)+j_b*np.kron(identity,kinetic)
    material_total = 2*(j_a+j_b)*np.eye(L**2)
    defect = 1-(1+sqrt(2))**2/9
    # Two deterministic calibrated poles and, for the first head, their
    # normalized positive superposition on tooth 2, which attains the bound.
    sharp = np.array([[1,0],[0,1],[1/sqrt(2),1/sqrt(2)]], complex)
    fixed = np.array([[1,0],[0,1],[0,1]], complex)
    # Complex, unequal page phases and no reflection symmetry.
    complex_head = np.array([[1,0],[0,1j],[.8,.6]],complex)
    row={}
    for name, head in (("minimum",sharp),("step",fixed),("complex",complex_head)):
        amplitudes = np.fft.fft(head,axis=0)/L
        weights = (abs(amplitudes)**2).sum(axis=1)
        assert abs(sum(weights)-1)<1e-12
        prediction = 1.5*(1-weights[0])*(material_total-h)
        assert np.linalg.norm(averaged_heat(h,head)-prediction)<1e-12
        if name=="complex":
            assert abs(weights[1]-weights[2])>.05
        if name=="minimum":
            assert abs(1-weights[0]-defect)<1e-12
        row[name] = [number(x) for x in weights]
    examples = []
    supplied_trit_pair = relative_state([(0,1)])
    move_one_body = np.kron(shift,identity)
    successful_superposition = (.5*np.eye(9)+.5*move_one_body) @ supplied_trit_pair
    filter_probability = float(np.vdot(successful_superposition,successful_superposition).real)
    assert abs(filter_probability-.5)<1e-12
    for pair in ((0,1),(1,2)):
        psi = relative_state([(d,1/sqrt(2)) for d in pair])
        loaded = np.linalg.matrix_power(move_one_body,pair[0]) @ successful_superposition
        assert np.linalg.norm(loaded/sqrt(filter_probability)-psi)<1e-12
        momentum = abs(np.fft.fft2(psi.reshape(3,3),norm="ortho"))**2
        examples.append({"initial_energy":number(mean(psi,h)),
                         "joint_momentum_distribution":np.round(momentum,9).tolist(),
                         "unshifted_heat":number(mean(psi,effect(h,fixed,0,1)-h)),
                         "scrambled_heat":number(mean(psi,averaged_heat(h,fixed)))})
    assert examples[0]["joint_momentum_distribution"]==examples[1]["joint_momentum_distribution"]
    assert [x["unshifted_heat"] for x in examples]==[1.,0.]
    sectors = []
    for K in range(3):
        energies = [j_a*2*(1-cos(2*pi*k/3))+j_b*2*(1-cos(2*pi*(K-k)/3))
                    for k in range(3)]
        weights = [exp(-E/src["thermal_energy_over_K"]) for E in energies]
        avg = sum(E*w for E,w in zip(energies,weights))/sum(weights)
        sectors.append({"mean_energy":number(avg),
                        "balanced_sharp_per_hit":number(1.5*defect*(2*(j_a+j_b)-avg))})
    # No thermal postulate in the budget from a separate initial-energy check.
    error = src["write_error_on_two_clamped_positions"]
    affinity = 2*sqrt(error*(1-error))
    defect_floor = 1-(1+sqrt(2+2*affinity))**2/9
    upper, channel_error = 1.05,.01
    safe = src["source_zero_arrival_floor"] * (
        1.5*defect_floor*(2*(j_a+j_b)-upper) - 3*(j_a+j_b)*channel_error)
    return {"energy_unit":"K (here J_A+J_B=K)", "q_weights_0_1_2":row,
            "unknown_partner_operator_identity_checked_on_dimension":9,
            "same_initial_spectrum_counterexamples":examples, "thermal_example":sectors,
            "error_design":{"endpoint_error":error, "one_minus_w0_floor":number(defect_floor),
            "initial_energy_upper":upper,"conditioned_channel_half_trace_error":channel_error,
            "all_source_zero_energy_increase_floor":number(safe)},
            "one_2035_named_trit_per_loaded_root_probability":3/16,
            "counterexample_material_ready_per_loaded_root":number(3/16*filter_probability),
            "counterexample_and_independent_trit_per_two_loaded_roots":number((3/16)**2*filter_probability)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    payload=(json.dumps(run(),indent=2)+"\n").encode("utf8")
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if payload!=path.read_bytes():
            raise ValueError("independent mechanical identity or counterexample changed")
    else:
        path.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
