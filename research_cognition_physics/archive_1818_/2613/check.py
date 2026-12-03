"""Finite source, shared spatial predictions and optional resonant equilibration."""
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def count_shells(capacity, multiplicities):
    counts = [1] + [0]*capacity
    for k,g in enumerate(multiplicities,1):
        for _ in range(g):
            for m in range(k,capacity+1):
                counts[m] += counts[m-k]
    return counts


def microcanonical(capacity, multiplicities):
    counts=count_shells(capacity,multiplicities)
    omega=counts[capacity]
    means=[sum(counts[capacity-j*k] for j in range(1,capacity//k+1))/omega
           for k in range(1,len(multiplicities)+1)]
    temperatures=[k/math.log1p(1/nbar) for k,nbar in enumerate(means,1)]
    assert abs(sum((k+1)*g*y for k,(g,y) in enumerate(zip(multiplicities,means)))-capacity)<1e-10
    return {"states":omega,"occupations":means,"killing_thermometer_readings":temperatures}


def possible_occupations(total, energies):
    if not energies:
        if total==0:
            yield ()
        return
    k=energies[0]
    for n in range(total//k+1):
        for rest in possible_occupations(total-n*k,energies[1:]):
            yield (n,)+rest


def real_interaction(states, removal, addition):
    """One Hermitian number-preserving hopping or resonant cubic operator."""
    address={s:i for i,s in enumerate(states)}
    h=np.zeros((len(states),len(states)))
    for index,s in enumerate(states):
        nxt=list(s)
        weight=1.
        for mode in removal:
            weight*=math.sqrt(nxt[mode])
            if weight==0:
                break
            nxt[mode]-=1
        if weight==0:
            continue
        for mode in addition:
            nxt[mode]+=1
            weight*=math.sqrt(nxt[mode])
        dest=address[tuple(nxt)]
        h[index,dest]+=weight
        h[dest,index]+=weight
    return h


def finite_exchange():
    conf=SPEC["small_example"]
    cap=conf["total_quanta"]
    energies=(1,2,3,1,2,3)
    states=list(possible_occupations(cap,energies))
    recipes=[((i,),(i+3,)) for i in range(3)]+[((0,0),(1,)),((0,1),(2,))]
    idle=conf["holding_probability"]
    kernel=idle*np.eye(len(states))
    first_only=idle*np.eye(len(states))
    for i,(rem,add) in enumerate(recipes):
        h=real_interaction(states,rem,add)
        eig,vec=np.linalg.eigh(h)
        u=(vec * np.exp(-1j*conf["interaction_time"]*eig)) @ vec.T
        transition=abs(u)**2
        assert np.allclose(transition,transition.T,atol=1e-12)
        kernel+=(1-idle)*transition/len(recipes)
        if i<3:
            first_only+=(1-idle)*transition/3
    assert np.max(abs(kernel.sum(axis=1)-1))<2e-13
    spectrum=np.linalg.eigvalsh(kernel)
    assert np.count_nonzero(spectrum>1-1e-10)==1
    conserved_without_conversion=np.count_nonzero(np.linalg.eigvalsh(first_only)>1-1e-10)
    assert conserved_without_conversion>1
    rho=spectrum[-2]
    steps=math.ceil(math.log(.01/(.5*math.sqrt(len(states)-1)))/math.log(rho))
    brute=0.5*abs(np.linalg.matrix_power(kernel,steps)-1/len(states)).sum(axis=1).max()
    assert brute<=.01+1e-11
    m=microcanonical(cap,[2,2,2])
    assert m["states"]==len(states)
    assert np.allclose(np.mean(states,axis=0)[:3],m["occupations"])
    return {"size":len(states),"stationary_components_hopping_only":int(conserved_without_conversion),
            "second_eigenvalue":rho,"steps_guaranteeing_worst_total_variation_0.01":steps,
            "worst_actual_total_variation_at_that_step":brute,
            "upper_record_bits_for_occupations_per_step":math.ceil(math.log2(len(states))),
            "single_mode_thermometer_readings_at_stationarity":m["killing_thermometer_readings"]}


def route_test(weights):
    w=sum(weights)
    lane_energies=np.array([9.,0.,0.,0.,0.,3.]) # Arbitrary highly nonuniform ancestry
    sums=np.cumsum([0]+weights)
    regional=np.array([[np.roll(lane_energies,s)[l:r].sum() for l,r in zip(sums,sums[1:])]
                       for s in range(w)])
    assert np.allclose(regional.mean(axis=0),np.array(weights)/w*lane_energies.sum())
    # Orthogonal material+idle-history partners. Coherent routing is a permutation,
    # even if the two initial material baselines are not classically separable.
    inp=np.zeros((w,2),complex)
    inp[0,0]=1/math.sqrt(2)
    inp[4,1]=1j/math.sqrt(2)
    out=np.stack([np.roll(inp,s,axis=0)/math.sqrt(w) for s in range(w)])
    recovered=sum(np.roll(out[s],-s,axis=0) for s in range(w))/math.sqrt(w)
    assert np.allclose(recovered,inp)
    # Compare Heisenberg operators on the partner, not just region probabilities.
    for (l,r),frac in zip(zip(sums,sums[1:]),np.array(weights)/w):
        partner=sum(a[l:r].T @ a[l:r].conj() for a in out)
        assert np.allclose(partner,frac*inp.T@inp.conj())
    # A one-hot tag belongs to the same indivisible transport unit. The arriving
    # address, rather than a second copy of the intended command, records the move.
    coupled = np.zeros((w,w,w,2), complex)  # command, arrived tag, business, partner
    for s in range(w):
        coupled[s,s] = out[s]
    tag_receipts = np.sum(abs(coupled)**2,axis=(2,3))
    assert np.allclose(tag_receipts,np.eye(w)/w)
    faulty_match = sum(1 for s in range(w) if s == 0)/w
    return {"actual_tag_agrees_with_command":round(float(np.trace(tag_receipts)),12),
            "agreement_if_only_commands_copy_and_no_unit_moves":faulty_match,
            "worst_case_input_regional_mean":regional.mean(axis=0).tolist(),
            "first_region_values_by_shared_offset":regional[:,0].tolist(),
            "coherently_recovered_partner_fidelity":float(abs(np.vdot(inp,recovered))**2)}


def main():
    weights=SPEC["lanes_by_region"]
    modes=[sum(weights)*n for n in SPEC["modes_each_lane"]]
    out={"ready_input":route_test(weights),"small_real_exchange":finite_exchange(),
         "after_full_shell_mixing":{str(m):microcanonical(m,modes) for m in SPEC["killing_energy_quanta"]}}
    delta=SPEC["calibration"]["absolute_share_error"]
    alpha=1-SPEC["calibration"]["confidence"]
    out["independent_offsets_equal_energy_packets_per_predeclared_region"]=math.ceil(math.log(2/alpha)/(2*delta**2))
    return out


def normalize(a):
    if isinstance(a,dict):
        return {k:normalize(v) for k,v in a.items()}
    if isinstance(a,list):
        return [normalize(v) for v in a]
    if isinstance(a,(float,np.floating)):
        return round(float(a),10)
    return a


data=normalize(main())
path=HERE/"results.json"
if "--check" in sys.argv:
    assert json.loads(path.read_text(encoding="utf-8"))==data
else:
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print("PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
