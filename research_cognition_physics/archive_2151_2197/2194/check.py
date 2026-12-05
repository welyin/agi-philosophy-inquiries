"""One restored birth source; exact cold batch, bounded budget and calorimeter holdout."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]/CFG["seed_module_directory"]))
import quantum_recursive_ports as native
import seed_router_logical_computation as logic

K = np.kron
I = np.eye(2)
H = np.array([[1,1],[1,-1]])/math.sqrt(2)
Z = np.diag([1,-1])
CNOT = np.eye(4)[[0,1,3,2]]
ZERO = I[:,[0]]
WORD = list(product(range(2),repeat=4))


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)


def native_return():
    decode = K(Z,I)@CNOT@K(H,I)@CNOT
    old = K(ZERO,K(native.V@native.READY,native.BASIS[:,[0]]))
    flag_and_children = K(I[:,[1]],K(native.READY,native.READY))
    born = native.ROUTER@old
    same(born, flag_and_children@native.ENCODE)
    same(decode@native.ENCODE,K(I,ZERO))
    phi = float(F(CFG["phase_over_pi"]))*math.pi
    biased = H@np.diag([1,np.exp(1j*phi)])@H
    swap = np.eye(4)[[0,2,1,3]]
    # Both columns of original root and an actual clean page.
    double = H@np.diag([1,np.exp(2j*phi)])@H
    for pulse, bias in [(H,F(1,2)),(biased,F(1,4)),(double,F(3,4))]:
        state = K(decode@flag_and_children.T@born,ZERO)
        state = K(I,swap) @ K(I,K(pulse,I)) @ state
        back = K(native.ROUTER.T@flag_and_children@decode.T,I)@state
        same(back,K(old,pulse@ZERO))
        same(abs((pulse@ZERO)[1,0])**2,float(bias))
    logic.compute_gate()
    toffoli = logic.target_gate()
    for a,b in product(range(2),repeat=2):
        inp=4*a+2*b
        assert np.argmax(toffoli[:,inp])==inp+(a&b)
    # Page-controlled same-gap exchange of an empty receiver and loaded donor.
    gate=np.zeros((8,8))
    energies=np.array([b+c for a,b,c in product(range(2),repeat=3)])
    for a,b,c in product(range(2),repeat=3):
        initial=4*a+2*b+c
        final=4*a+(2*c+b if a else 2*b+c)
        gate[final,initial]=1
    same(gate.T@gate,np.eye(8))
    same(gate@np.diag(energies),np.diag(energies)@gate)
    return {"columns_of_original_32_dimensional_router":2,
            "known_source_returns_for_both_records":True}


def costs(b, r, slots):
    odds=r**b
    p=odds/(1+odds)
    one=(1+odds)/2
    optimum=one**slots
    weighted=[odds**sum(w)/2**slots for w in WORD]
    assert sum(weighted)==optimum
    for word, weight in zip(WORD,weighted):
        assert weight/optimum==p**sum(word)*(1-p)**(slots-sum(word))
    return {"cold_probability":str(p), "minimum_uniform_record_budget":b*slots,
            "optimal_acceptance_at_minimum_budget":str(optimum),
            "mean_fair_calls_to_fill_four":str(slots/one),
            "mean_biased_calls_to_fill_four":str(slots*sum(r**j for j in range(b))/(1+odds)),
            "four_slots_ready_by_own_cap":float((1-(1-one)**CFG["per_slot_attempt_cap_example"])**slots),
            "initial_cold_energy_in_half_delta_units":str(slots*b*p)}


def swap_pulse(prob, a, b):
    # Original 2192 single-excitation exchange with amplitude -i sqrt(lambda).
    output=np.eye(8,dtype=complex)
    for bits in product(range(2),repeat=3):
        if bits[a]==bits[b]:
            continue
        moved=list(bits)
        moved[a],moved[b]=moved[b],moved[a]
        col=sum(x*2**(2-j) for j,x in enumerate(bits))
        row=sum(x*2**(2-j) for j,x in enumerate(moved))
        output[col,col]=math.sqrt(float(1-prob))
        output[row,col]=-1j*math.sqrt(float(prob))
    same(output.conj().T@output,np.eye(8))
    return output


def response(pulse):
    table={}
    u=swap_pulse(F(1,2),1,2)@swap_pulse(pulse,0,1)
    for a,b in product(range(2),repeat=2):
        plus=(1-b)*(a+(1-a)*pulse)/2
        minus=b*(1-a)*(1-pulse)/2
        slots={1:plus,-1:minus,0:1-plus-minus}
        weights=abs(u[:,4+2*a+b])**2
        for y,w in slots.items():
            same(sum(p for j,p in enumerate(weights) if j%2-b==y),float(w))
        table[a,b]=slots
    return table


def calorimetry(r, readout):
    p=r/(1+r)
    baseline={w:p**sum(w)*(1-p)**(4-sum(w)) for w in WORD}
    even_min=min(base for w,base in baseline.items() if sum(w)%2==0)
    odd_min=min(base for w,base in baseline.items() if sum(w)%2==1)
    transitions=response(F(readout["material_bins_odd_gap_in_units_of_half_delta"]["1"]["prep_swap_probability"]))
    stats={}
    for delta in (-even_min, F(0), odd_min):
        law={w:base+(-1)**sum(w)*delta for w,base in baseline.items()}
        assert sum(law.values())==1 and min(law.values())>=0
        for j in range(4):
            for w in WORD:
                flip=tuple(1-t if i==j else t for i,t in enumerate(w))
                assert law[w]+law[flip]==baseline[w]+baseline[flip]
        joint={(l,h):F(0) for l,h in product((-1,0,1),repeat=2)}
        for (a,b,c,d),weight in law.items():
            for pair in joint:
                l,h=pair
                joint[pair]+=weight*transitions[a,b][l]*transitions[c,d][h]
        signed=sum(l*h*p0 for (l,h),p0 in joint.items())
        active=sum(abs(l*h)*p0 for (l,h),p0 in joint.items())
        assert signed==F(1,225) and sum(joint.values())==1
        assert active==F(1,25)+F(25,36)*delta
        stats[str(delta)]={"both_active":str(active),"both_rise":str(joint[1,1]),
                           "signed_product_in_gap_squared":str(signed)}
    assert stats["0"]["both_rise"]==readout["both_local_Bs_rise_given_first_paid_tier_only"]["product_supplies"]
    return stats


def run():
    r=F(CFG["nominal_record_bias"])
    thermal=json.loads((HERE/CFG["thermal_calibration"]).read_text(encoding="utf8"))
    assert CFG["number_of_cold_slots_per_band"]==4
    rates={str(b):costs(b,r,4) for b in CFG["band_multipliers"]}
    for b,t in rates.items():
        assert t["cold_probability"]==thermal["material_bins_odd_gap_in_units_of_half_delta"][b]["p_cold"]
    p_d1=thermal["source_abs_imbalance_0_1_2_3_all_ready"][1]
    heat=calorimetry(r,thermal)
    changed_r=F(3,4)
    changed_cold=changed_r/(1+changed_r)
    swap_probability=F(thermal["material_bins_odd_gap_in_units_of_half_delta"]["1"]["prep_swap_probability"])
    kernel=response(swap_probability)
    observed={s:sum(changed_cold**(a+b)*(1-changed_cold)**(2-a-b)*kernel[a,b][s]
                    for a,b in product(range(2),repeat=2)) for s in [-1,1]}
    changed_activity=(observed[-1]+observed[1])**2
    assert changed_activity==F(1369,21609)
    return {"physical_source":native_return(), "per_band":rates,
            "two_identical_phase_contacts_instead_of_one_fixed_thermal_gates":{
                "each_cold_slot_excitation_probability":str(changed_cold),
                "one_site_rise_and_fall":[str(observed[1]),str(observed[-1])],
                "both_sites_active_conditional_d1":str(changed_activity),
                "old_all_ready_d1_and_both_active_no_prep_deadline":round(p_d1*float(changed_activity),12)},
            "single_paid_band_fourth_order_holdout":heat,
            "old_all_ready_d1_and_both_active_no_prep_deadline":round(p_d1/25,12),
            "old_all_ready_d1_and_both_active_with_one_minimal_budget_batch":
                round(p_d1*float(F(rates["1"]["optimal_acceptance_at_minimum_budget"]))/25,12)}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    buf=json.dumps(result,indent=2,sort_keys=True)+"\n"
    path=HERE/"results.json"
    if args.check:
        if result!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("results.json differs")
    else:
        path.write_text(buf,encoding="utf8")
    print("2194 independent cold supply PASS",hashlib.sha256(buf.encode()).hexdigest()[:12])
