"""All two-star and neutral calorimeter energy outcomes, with the original position pages."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
spec = importlib.util.spec_from_file_location("paid_page", HERE/CFG["original_instrument"])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def scalar(x):
    return round(float(x), 11) or 0.0


def spectrum():
    source=json.loads((HERE/CFG["original_star"]).read_bytes())
    t=np.sqrt(source["squared_real_hopping_over_K_squared"])
    h=np.zeros((4,4))
    h[:3,3]=h[3,:3]=-t
    h[3,3]=source["hub_detuning_over_K"]
    e,u=np.linalg.eigh(h)
    labels=np.rint(e*2).astype(int)
    assert max(abs(e-labels/2))<1e-12
    temperature=json.loads((HERE/CFG["original_temperature"]).read_bytes())["k_B_T_over_link_stiffness"]
    modes=list(product(range(4),repeat=2))
    energy=np.array([int(labels[a]+labels[b]) for a,b in modes])
    p=np.exp(-energy/(2*temperature))
    p/=sum(p)
    return labels, modes, energy, np.kron(u,u), p


def swap_calibration(labels):
    ident=np.eye(16)
    swap=ident.reshape(4,4,16).swapaxes(0,1).reshape(16,16)
    total=np.diag(np.add.outer(labels,labels).reshape(-1))
    assert np.array_equal(swap@total,total@swap)
    for x in CFG["swap_probabilities"]:
        pulse=np.sqrt(1-x)*ident-1j*np.sqrt(x)*swap
        assert np.allclose(pulse.conj().T@pulse,ident)
        # Any different incident mode pair changes with the specified probability.
        for a,b in product(range(4),repeat=2):
            if a!=b:
                assert abs(abs(pulse[4*b+a,4*a+b])**2-x)<1e-12


def joint_preparations(energy,p):
    levels=sorted(set(energy))
    mass=np.array([p[energy==e].sum() for e in levels])
    assert max(mass)<0.5
    ends=np.r_[0.,np.cumsum(mass)]
    # Uniform U and U+1/2 (on the unit circle) produce equal marginals with no matches.
    opposite=np.zeros((len(levels),len(levels)))
    for a,b in product(range(len(levels)),repeat=2):
        for shift in [-0.5,0.5]:
            opposite[a,b]+=max(0.,min(ends[a+1],ends[b+1]+shift)-max(ends[a],ends[b]+shift))
    def lift(level_joint):
        which=np.searchsorted(levels,energy)
        split=p/mass[which]
        return level_joint[which[:,None],which[None,:]]*np.outer(split,split)
    supply={"independent":np.outer(p,p),"same_total_energy":lift(np.diag(mass)),
            "no_equal_total_energy":lift(opposite)}
    for table in supply.values():
        assert np.allclose(table.sum(axis=0),p) and np.allclose(table.sum(axis=1),p)
        assert np.min(table)>=-1e-14
    return levels,mass,supply


def calorimeter(ports,energy,labels,modes,preparation,fraction):
    # labels, work, bath heat are integers in K/2, allowing exact bin matching.
    counts=defaultdict(float)
    for b,amplitude in enumerate(ports):
        transition=abs(amplitude)**2
        for i,j in zip(*np.nonzero(preparation)):
            ja,jb=modes[j]
            for f,(fa,fb) in enumerate(modes):
                prob=preparation[i,j]*transition[f,i]
                if prob<1e-18:
                    continue
                w=int(energy[f]-energy[i])
                da,db=int(labels[fa]-labels[ja]),int(labels[fb]-labels[jb])
                for ta,tb in product((0,1),repeat=2):
                    conditional=(fraction if ta else 1-fraction)*(fraction if tb else 1-fraction)
                    if conditional:
                        counts[b,w,ta*da+tb*db]+=prob*conditional
    assert abs(sum(counts.values())-1)<2e-12
    return counts


def summarize(law):
    equal=unconditional_work=unconditional_heat=second=0.
    selected=np.zeros(3)
    per_page=np.zeros((2,3))
    for (b,w,q),p in law.items():
        equal+=p*(w==q)
        unconditional_work+=p*w/2
        unconditional_heat+=p*q/2
        second+=p*((q-w)/2)**2
        per_page[b]+=p*np.array([1,w/2,q/2])
        if b==0 and w==2*CFG["work_condition_over_K"]:
            selected+=p*np.array([1,q/2,q<0])
    return {"mean_W_over_K":scalar(unconditional_work),"mean_Q_over_K":scalar(unconditional_heat),
            "P_Q_equals_W":scalar(equal),"mean_squared_Q_minus_W_over_K2":scalar(second),
            "each_page_conditional_mean_W_Q_over_K":[list(map(scalar,row[1:]/row[0])) for row in per_page],
            "page00_and_work_plus24_probability":scalar(selected[0]),
            "on_that_bin_mean_Q_over_K":scalar(selected[1]/selected[0]),
            "on_that_bin_P_Q_negative":scalar(selected[2]/selected[0])}


def evaluate():
    labels,modes,energy,basis,p=spectrum()
    swap_calibration(labels)
    levels,mass,supply=joint_preparations(energy,p)
    old_results=json.loads((HERE/CFG["independent_work_reference"]).read_bytes())
    output={}
    for sign,expected in zip((1,-1),old_results["two_relative_page_devices"]):
        ports=[basis.conj().T@ptr@basis for ptr in old.pages(sign)]
        summary={}
        for mode,table in supply.items():
            out=summarize(calorimeter(ports,energy,labels,modes,table,1))
            assert abs(out["mean_W_over_K"]-expected["mean_material_energy_over_K"])<2e-10
            assert out["mean_Q_over_K"]==out["mean_W_over_K"]
            assert abs(out["page00_and_work_plus24_probability"]-expected["page00_plus_gap"])<1e-11
            summary[mode]=out
        full=summary["independent"]
        assert abs(full["P_Q_equals_W"]-sum(mass**2))<1e-10
        assert abs(full["mean_squared_Q_minus_W_over_K2"]-2*np.average((energy/2-p@(energy/2))**2,weights=p))<1e-9
        assert summary["same_total_energy"]["P_Q_equals_W"]==1
        assert summary["no_equal_total_energy"]["P_Q_equals_W"]==0
        for fraction in [0.,0.5]:
            sample=summarize(calorimeter(ports,energy,labels,modes,supply["independent"],fraction))
            assert abs(sample["mean_Q_over_K"]-fraction*full["mean_W_over_K"])<2e-11
            summary["independent_swap_fraction_"+str(fraction)]=sample
        output[str(sign)]=summary
    mean_input=p@(energy/2)
    variance_input=p@((energy/2-mean_input)**2)
    hit=sum(mass**2)
    return {"prefill_total_energy_over_K":[int(n)/2 for n in levels],
            "prefill_probabilities":list(map(scalar,mass)),
            "unconditional_rms_Q_minus_W_independent_full_over_K":scalar(np.sqrt(2*variance_input)),
            "ten_independent_trials_probability_of_not_seeing_both_outcomes":scalar(hit**10+(1-hit)**10),
            "records_by_hub_sign":output}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    raw=(json.dumps(evaluate(),indent=2,ensure_ascii=False)+"\n").encode()
    out=HERE/"results.json"
    if verify:
        if raw!=out.read_bytes():
            raise ValueError("Finite heat records or conserved-mode swap changed")
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
