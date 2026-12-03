"""Build the two-leaf pulses on real six-slot words and test their nine source standards."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(value, expected):
    np.testing.assert_allclose(value, expected, atol=3e-12, rtol=0)


def number(value):
    return round(float(np.real(value)), 12) + 0.0


def exchange_at(slot):
    result = np.zeros((64, 64))
    for state in range(64):
        difference = ((state >> slot) ^ (state >> (slot+3))) & 1
        target = state ^ (difference << slot) ^ (difference << (slot+3))
        result[target, state] = 1
    return result


def packet(a, b):
    return (1 << a) + (1 << (b+3))


def data():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = runpy.run_path(str(HERE/cfg["source"]))
    amplitudes = []
    original_phases = []
    for root in (0,1):
        raw, phase, _ = old["prepared_leaf_pairs"](root)
        selected = old["block"](raw,cfg["local_weight"])
        close(selected, selected[0,0]*np.eye(3))
        close(np.linalg.norm(selected)**2, 3/8)
        amplitudes.append(selected[0,0]/abs(selected[0,0])/phase)
        original_phases.append(phase)
    close(amplitudes[0]/amplitudes[1], 1j)
    # All following active-state operations are independent of the original roots.
    # Sort each spent six-slot word, then reverse the orientation on control s=0.
    basis6 = range(64)
    full_plus = 7
    for state in basis6:
        if state.bit_count()!=3:
            continue
        live = [b for b in range(6) if state & (1<<b)]
        empty = [b for b in range(6) if not state & (1<<b)]
        permutation = live + empty
        sorted_word = sum(((state >> old_bit)&1)<<new_bit for new_bit,old_bit in enumerate(permutation))
        assert sorted_word==full_plus and sorted_word^63==56
    reset_before_inverse = np.diag(np.array(original_phases)*np.array(amplitudes))*np.array(amplitudes).conj()
    reset = np.diag(original_phases).conj().T @ reset_before_inverse
    close(reset,np.eye(2))
    close(np.kron(reset,reset),np.eye(4))   # operator equality includes any partner

    pos=[packet(a,b) for a,b in itertools.product(range(3),repeat=2)]
    proj_basis=np.eye(64)[:,pos]
    swap=[exchange_at(s) for s in range(3)]
    whole=swap[0]@swap[1]@swap[2]
    sector_swap=proj_basis.T@whole@proj_basis
    pplus=(np.eye(9)+sector_swap)/2
    eye=np.eye(64)
    pulse_angle = np.pi/4
    def turn(s, direction):
        return np.cos(pulse_angle)*eye - 1j*direction*np.sin(pulse_angle)*swap[s]
    standard=[]
    positives=[]
    for a in range(3):
        standard.append(proj_basis.T@eye[:,packet(a,a)])
        positives.append(True)
    for a,b in itertools.combinations(range(3),2):
        idx=[packet(a,b),packet(b,a)]
        doublet = eye[:,idx]
        for label, sign in (("plus",1),("minus",-1)):
            direction=cfg["sign_of_second_pulse_relative_to_first"][label]
            u=turn(b,direction)@turn(a,1)
            eig=np.array([1.,sign])/np.sqrt(2)
            wanted=doublet@eig
            close(doublet.T@u@doublet,np.outer(eig,eig))
            close(proj_basis@proj_basis.T@u@doublet,doublet@np.outer(eig,eig))
            close(whole@wanted,sign*wanted)
            # The unordered two-root preparation is a real maximally entangled order doublet.
            joint = doublet @ (np.eye(2)/np.sqrt(2))
            selected = proj_basis@(proj_basis.T@u@joint)
            close(np.linalg.norm(selected)**2,.5)
            close(selected, np.outer(wanted,eig)/np.sqrt(2))
            # The unused corner (opposite pulse orientation) provides an independent null.
            for peer_sign in (1,-1):
                peer=doublet@np.array([1,peer_sign])/np.sqrt(2)
                close(np.linalg.norm(proj_basis.T@u.conj().T@peer)**2,float(sign==peer_sign))
            # Missing-order information leaves the peer as a mixture, even if local preparation works.
            close(sum(np.linalg.norm(proj_basis.T@u.conj().T@doublet[:,i])**2/2 for i in range(2)),.5)
            standard.append(proj_basis.T@wanted)
            positives.append(sign==1)
    columns=np.column_stack(standard)
    close(columns.T@columns,np.eye(9))
    close(columns[:,positives]@columns[:,positives].T,pplus)
    npos=int(round(np.trace(pplus)))
    nneg=9-npos
    assert (npos,nneg)==(6,3)
    h=(3/8)**2
    # One source pair of pairs. Only one preparation station filters; the peer is already a standard.
    unequal_accepted=h*(2/3)*.5
    uniform_accepted=h*(1/3*.5+2/3*.5)
    t=cfg["misalignment_example_radians"]
    good,bad=0,4   # equal address 00 and antisymmetric 01
    assert positives[good] and not positives[bad]
    vector1,vector2=columns[:,good],columns[:,bad]
    tilted=np.cos(t)*vector1+np.sin(t)*vector2
    effect=pplus-np.outer(vector1,vector1)+np.outer(tilted,tilted)
    diagonal=np.diag(columns.T@effect@columns)
    budget=sum(1-v if pos else v for v,pos in zip(diagonal,positives))
    close(budget,2*np.sin(t)**2)
    distance=np.linalg.norm(effect-pplus,2)
    close(distance,np.sin(t))
    assert distance**2 <= budget+1e-12
    angle=cfg["unregistered_relative_order_phase_radians"]
    mirror = (1+np.cos(angle))/2
    pulse_error=cfg["leaf_pulse_error_radians"]
    for sign in (1,-1):
        for e1,e2 in itertools.product((-pulse_error,0,pulse_error),repeat=2):
            aa=pulse_angle+e1
            bb=-sign*pulse_angle+e2
            k=np.cos(aa)*np.cos(bb)*np.eye(2)-np.sin(aa)*np.sin(bb)*np.eye(2)[::-1]
            desired=np.array([1.,sign])/np.sqrt(2)
            other=np.array([1.,-sign])/np.sqrt(2)
            bad_fraction=np.linalg.norm(k@other)**2/np.linalg.norm(k)**2
            assert bad_fraction<=np.sin(2*pulse_error)**2+1e-12
            close(np.linalg.norm(k@desired),abs(np.cos(aa+sign*bb)))
    stats=cfg["finite_example"]
    tests=stats["stations"]*stats["words"]
    per_word=1-(stats["family_failure_probability"]/tests)**(1/stats["trials_per_word_per_station"])
    previous=json.loads((HERE/cfg["previous_work_comparison"]).read_bytes())
    return {"round":2015, "conditioned_births":30, "spectators_per_tree":10,
            "root_phase_minus_over_plus_after_birth":[number((amplitudes[0]/amplitudes[1]).real),number((amplitudes[0]/amplitudes[1]).imag)],
            "per_two_roots":{"weight_one_both":number(h),"unequal_one_preselected_sign":number(unequal_accepted),
              "each_of_nine_in_randomized_uniform_menu":number(uniform_accepted/9),
              "all_uniform_menu":number(uniform_accepted),"mean_two_tree_attempts_per_uniform_success":number(1/uniform_accepted)},
            "swap_sign_rank":[npos,nneg],"miscalibrated_sharp_effect":{"largest_probability_error":number(distance),"nine_error_sum":number(budget)},
            "reversed_meter_masking_max_acceptance":number(2/3),"peer_same_sign_with_order_phase":number(mirror),
            "angle_error_bound_on_local_impurity":number(np.sin(2*pulse_error)**2),
            "finite_illustration":{"per_word_upper":number(per_word),"any_input_effect_error_upper":number(np.sqrt(9*per_word))},
            "previous_two_meter_upper_example":previous["rows"]["calibrated_error_example"]["sharp_j4"]["wrong"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=data()
    output=json.dumps(result,indent=2,ensure_ascii=False)+"\n"
    path=HERE/"results.json"
    if check:
        assert result==json.loads(path.read_bytes()),"frozen output differs"
    else:
        path.write_bytes(output.encode())
    print("2015 OK",hashlib.sha256(output.encode()).hexdigest()[:12])
