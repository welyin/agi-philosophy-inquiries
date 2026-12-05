"""Three physical colour indices, a Fock slot order and a charged reaction ledger."""
import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def generators():
    gen = []
    for i,j in itertools.combinations(range(3),2):
        m = np.zeros((3,3),complex)
        m[i,j]=m[j,i]=0.5
        gen.append(m)
        m = np.zeros_like(m)
        m[i,j],m[j,i] = -0.5j,0.5j
        gen.append(m)
    return gen+[np.diag([1,-1,0])/2, np.diag([1,1,-2])/(2*math.sqrt(3))]


def kron3(array):
    return np.kron(np.kron(array[0],array[1]),array[2])


def filled_singlet():
    tensor=np.zeros((3,3,3))
    for p in itertools.permutations(range(3)):
        inversions=sum(i>j for i,j in itertools.combinations(p,2))
        tensor[p]=(-1)**inversions/math.sqrt(6)
    return tensor.reshape(-1)


def link_colour(charge_conjugate):
    gen=generators()
    if charge_conjugate:
        gen=[-m.conj() for m in gen]
    singlet=filled_singlet()
    result=[]
    residuals=[]
    for occupied in range(4):
        quadratic=np.zeros((27,27),complex)
        for m in gen:
            total=np.zeros_like(quadratic)
            for leg in range(occupied):
                factors=[np.eye(3)]*3
                factors[leg]=m
                total+=kron3(factors)
            quadratic+=total@total
        eigen=(singlet@quadratic@singlet).real
        residuals.append(float(np.linalg.norm(quadratic@singlet-eigen*singlet)))
        result.append(float(eigen))
    assert np.allclose(result,[0,4/3,4/3,0],atol=4.e-15)
    assert max(residuals)<5.e-15
    return result


def example(legs, charge, is_conjugate):
    # Exact energies prevent 1e-15 GeV pulses magnifying binary64 rounding
    # in an apparent residual of two common 0.2 GeV supports.
    ratios=[Fraction(0),Fraction(4,3),Fraction(4,3),Fraction(0)]
    mean_charge=0
    rest=[]
    fluxes=[]
    for k in range(4):
        if k:
            mean_charge+=legs[k-1]
        fluxes.append(mean_charge)
        rest.append(Fraction(15,100)*ratios[k]+Fraction(mean_charge**2,1000)
                    -Fraction(2,100)*math.comb(k,2))
    biases=[a-b for a,b in zip(rest,rest[1:])]
    assert all(right-left+d==0 for left,right,d in zip(rest,rest[1:],biases))
    assert sum(biases)==-rest[-1]
    cas=link_colour(is_conjugate)
    return {"electric_flux_in_units_of_e_over_three":fluxes,
            "pure_tree_colour_C2":cas,
            "example_rest_energy_offsets_GeV":list(map(float,rest)),
            "example_resonance_biases_GeV":list(map(float,biases)),
            "reset_electric_edge_to_initial_with_no_return_current_allowed":charge==0}


def main():
    outputs={}
    for label,q in {"uud":[2,-1,2],"udd":[-1,2,-1]}.items():
        outputs[label]=example(q,sum(q),False)
        outputs["anti_"+label]=example([-v for v in q],-sum(q),True)

    singlet=filled_singlet()
    roots=np.exp(2j*np.pi*np.arange(3)/3)
    holonomy=np.diag(roots)
    # Compare two gauge-invariant singlet amplitudes, not a gauge-dependent
    # readout of one open edge's matrix in an arbitrary basis.
    common=kron3([holonomy]*3)@singlet
    split=kron3([holonomy,np.eye(3),np.eye(3)])@singlet
    full_overlap=abs(np.vdot(singlet,common))**2
    split_overlap=abs(np.vdot(singlet,split))**2
    assert abs(full_overlap-1)<3.e-15 and split_overlap<1.e-28
    # Resonant half pulses act on the position mask, with spin and passive
    # partner kept explicit. Profile after the kth pulse is the 1..k mask.
    state=np.zeros((8,2,2),complex)
    state[0]=np.diag([1,1])/math.sqrt(2)
    start=state.copy()
    masks=[]
    for leg in range(3):
        state=-1j*state[np.arange(8)^(1<<leg)]
        masks.append(int(np.argmax(np.linalg.norm(state,axis=(1,2)))))
    received=state[7].copy()
    for leg in reversed(range(3)):
        state=1j*state[np.arange(8)^(1<<leg)]
    assert masks==[1,3,7] and np.allclose(state,start)
    outputs["diagnostics"]={
        "arrived_masks":masks,"common_route_singlet_probability":round(full_overlap,12),
        "split_route_zero_singlet_with_all_slots_present":bool(split_overlap<1.e-28),
        "oneway_partner_fidelity":round(float(abs(np.vdot(start[0],received))**2),12),
        "roundtrip_error_with_inverse_phase":float(np.linalg.norm(state-start)),
        "one_way_three_hops_proper_seconds":3*math.pi*6.582119569e-25/(2.e-15),
        "trimer_dissociation_threshold_local_density_term_only_GeV":0.04,
    }
    return outputs


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    res=main()
    path=HERE/"independent_results.json"
    if check:
        old=json.loads(path.read_text(encoding="utf8"))
        for label,vals in res.items():
            assert vals.keys()==old[label].keys()
            for key,val in vals.items():
                assert np.allclose(val,old[label][key],rtol=1.e-12,atol=1.e-14),(label,key)
        print("Verified physical triplet paths, return, charge and split-route control.")
    else:
        path.write_text(json.dumps(res,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
