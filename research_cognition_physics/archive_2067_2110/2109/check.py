"""Two late local bits on the separated atoms, paid with one split quantum."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])


def read(path):
    return json.loads((HERE/path).read_bytes())


def transfer(out, source, dim):
    transition = np.zeros((dim,dim))
    transition[out,source] = 1
    return transition


def full_pulse(raising):
    # Raising is a direct sum of disjoint unit-amplitude resonant transitions.
    h = raising + raising.T.conj()
    assert np.allclose(h@h@h,h)
    pulse = np.eye(len(h)) - h@h - 1j*h
    assert np.allclose(pulse.conj().T@pulse,np.eye(len(h)))
    return pulse


def spin_blind_atomic_raising(masks, site):
    by_mask = {mask:i for i,mask in enumerate(masks)}
    result = np.zeros((len(masks),len(masks)))
    for column, mask in enumerate(masks):
        for spin in (0,1):
            ground, excited = 4*site + spin, 4*site + spin + 2
            if mask & (1 << ground):
                stripped = mask ^ (1 << ground)
                removed = (mask & ((1 << ground)-1)).bit_count()
                inserted = (stripped & ((1 << excited)-1)).bit_count()
                row = by_mask[stripped | (1 << excited)]
                result[row,column] += (-1)**(removed+inserted)
    return result


def paid_memory(epsilon):
    # First bit is the original second packet, others are the two named bank cells.
    split = full_pulse(transfer(3,4,8))
    energies = np.array([epsilon*((i>>2)+((i&1)+((i>>1)&1))/2) for i in range(8)])
    assert np.allclose(energies[:,None]*split,split*energies[None,:])
    assert np.allclose(split[:,4],-1j*np.eye(8)[:,3])
    # Original atom numbers are fixed to one per well, with canonical mode order.
    masks = [(1<<l)|(1<<r) for l in range(4) for r in range(4,8)]
    number_e = np.array([(k & 0b11001100).bit_count() for k in masks])
    banks = np.array([i.bit_count() for i in range(4)])
    energy = epsilon*(number_e[:,None] + banks[None,:]).reshape(-1)/2
    lower = transfer(0,1,2)
    pulses = []
    for site, bank in enumerate([np.kron(lower,I2),np.kron(I2,lower)]):
        pulse = full_pulse(np.kron(spin_blind_atomic_raising(masks,site),bank))
        assert np.allclose(energy[:,None]*pulse,pulse*energy[None,:])
        pulses.append(pulse)
    assert np.allclose(pulses[0]@pulses[1],pulses[1]@pulses[0])
    def code(left,right,bank):
        idx = [(4*(2*left+s)+(2*right+t))*4+bank for s,t in itertools.product(range(2),repeat=2)]
        return np.eye(64)[:,idx]
    original = code(0,0,3)
    accounts = {}
    for l,r in itertools.product(range(2),repeat=2):
        product = np.linalg.matrix_power(pulses[1],r)@np.linalg.matrix_power(pulses[0],l)
        bank = 2*(1-l)+(1-r)
        output = product@original
        assert np.allclose(output,(-1j)**(l+r)*code(l,r,bank))
        assert np.allclose(product.conj().T@output,original)
        deposited = epsilon*(l+r)/2
        accounts[f"{l}{r}"] = dict(orbital=deposited,bank_remainder=epsilon-deposited,
                                    occupied_wells=epsilon,total=2*epsilon)
    return accounts


def routing(high_laws, old_split):
    pairs = list(itertools.combinations(range(4),2))
    out = {}
    for name in old_split["batch_tests"]:
        law = high_laws[name]
        weights = list(map(Fraction,law["kinetic_high_count_0_1_2_from_two_meters"]))
        q = weights[2]
        assert sum(weights) == 1 and q == Fraction(old_split["batch_tests"][name]
                                                     ["retry_distribution_0_1_2_split_wells"][2])
        assert q/6 == Fraction(law["two_gap_absorption_release"][0])
        rates=[]
        for m in range(1,7):
            # On the H=2 branch each message fixes one unordered dispatch pair.
            assignments = itertools.combinations_with_replacement(pairs,m)
            best = max(sum(p in sent for p in pairs) for sent in assignments)
            assert best == m
            rates.append(str(q*best/6))
        out[name] = dict(best_two_packet_service_with_1_to_6_messages=rates,
                         two_high_ideal_retry=str(q),
                         two_high_first_split_attempt_only=str(q/2))
    return out


def held_out(cfg):
    e = cfg["selected_spin_error_per_axis_per_training_word"]
    step = 2*math.asin(math.sqrt(e))
    singlet = np.array([0,1,-1,0])/math.sqrt(2)
    axis = lambda t: math.cos(t)*Z+math.sin(t)*X
    # Realized in order A1--B0--A0--B1 along a great circle.
    a,b = [2*step,0], [step,3*step]
    def error(l,r):
        c = np.vdot(singlet,np.kron(axis(a[l]),axis(b[r]))@singlet).real
        return float((1+c)/2)
    for word in cfg["training_words"]:
        assert abs(error(*word)-e)<1e-13
    sharp = math.sin(min(math.pi/2,1.5*step))**2
    assert abs(error(*cfg["held_out_word"])-sharp)<1e-13
    projector = np.outer(singlet,singlet)
    assert np.allclose(projector,(np.eye(4)-sum(np.kron(P,P) for P in (X,Y,Z)))/4)
    max_spin_loss = 1.5*sharp
    local_fail = sum(cfg["selected_single_write_errors_left_right"])
    return dict(fourth_word_one_axis_error_sharp=round(sharp,10),
                fourth_word_singlet_fidelity_lower=round(1-max_spin_loss,10),
                fourth_word_both_bits_correct_lower=round(1-local_fail,10),
                fourth_word_singlet_and_both_correct_lower=round(1-max_spin_loss-local_fail,10))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=read("inputs.json")
    old=read(cfg["original_split_results"])
    source=read(cfg["spectral_calibration"])
    gap=source["tagged_kinetic"]-source["low_kinetic"]
    assert gap==old["source_energy_per_split_in_model_units"]
    assert old["high_localized_success_first_late"]==[0.5,0.5]
    assert old["singlet_left_spin_purity"]==0.5 and Fraction(*cfg["gap_ratio_orbital_over_packet"])==Fraction(1,2)
    result=dict(packet_gap=gap,orbital_gap=gap/2,
                four_spin_columns_preserved_for_all_four_words=True,
                energy_by_word=paid_memory(gap),
                buffer_and_routing=routing(read(cfg["two_meter_inventory"]),old),
                orbitals_of_full_packet_gap_necessary_packets_for_11=3,
                fourth_word=held_out(cfg))
    raw=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if parser.parse_args().check:
        assert dest.read_bytes()==raw,"stored results differ"
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
