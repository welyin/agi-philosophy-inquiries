"""Joint kinetic-energy and total-quasimomentum data on the two physical eight-tooth rings."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import pi
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(x):
    return round(float(x),12) or 0.0


def heat_operator(n, ja, jb, first_page_phase):
    k=2*pi*np.arange(n)/n
    f=np.exp(1j*np.outer(np.arange(n),k))/np.sqrt(n)
    transform=np.kron(f,f)
    energy=np.array([2*ja*(1-np.cos(a))+2*jb*(1-np.cos(b)) for a in k for b in k])
    h=(transform*energy)@transform.conj().T
    d=np.array([(a-b)%n for a in range(n) for b in range(n)])
    angles=np.minimum(d,n-d)*pi/n
    phase=np.exp(1j*first_page_phase*d*2*pi/n)
    operators=[phase*np.cos(angles),phase*np.sin(angles)]
    effective=sum(op.conj()[:,None]*h*op[None,:] for op in operators)-h
    mom=transform.conj().T@effective@transform
    a=np.cos(pi/n)*np.exp(1j*first_page_phase*2*pi/n)
    expected=np.array([2*(1-a.real)*(ja*np.cos(x)+jb*np.cos(y))
                       +2*a.imag*(ja*np.sin(x)-jb*np.sin(y)) for x in k for y in k])
    assert np.allclose(mom,np.diag(expected),atol=1e-12)
    return expected.reshape(n,n),energy.reshape(n,n),a


def run():
    old=json.loads((HERE/"../2131/inputs.json").read_text(encoding="utf8"))
    thermal=json.loads((HERE/"../2124/inputs.json").read_text(encoding="utf8"))
    n=old["ring_sites"]
    theta=thermal["k_B_T_over_link_stiffness"]
    assert n==8 and theta==24
    angles=2*pi*np.arange(n)/n
    e=1-np.cos(angles)
    w=np.exp(-e/theta)
    w/=sum(w)
    prior=np.outer(w,w)
    delta,energies,a=heat_operator(n,0.5,0.5,1)
    assert all(abs(energies[k,(4-k)%n]-2)<1e-12 for k in range(n))
    assert all(abs(delta[k,(4-k)%n])<1e-12 for k in range(n))
    groups=defaultdict(list)
    for k,l in np.ndindex(n,n):
        groups[(min(k,n-k),min(l,n-l),(k+l)%n)].append((k,l))
    coarse=lambda prob: np.array([sum(prob[q] for q in states) for states in groups.values()])
    totals=coarse(prior)
    lo=sum(t*min(delta[q] for q in states) for t,states in zip(totals,groups.values()))
    hi=sum(t*max(delta[q] for q in states) for t,states in zip(totals,groups.values()))

    def sorted_source(direction,strength):
        p=prior.copy()
        for k in range(1,n//2):
            l=(-k)%n
            amount=direction*strength*prior[k,l]
            p[k,l]+=amount
            p[l,k]-=amount
        assert p.min()>=0 and np.allclose(coarse(p),totals)
        current_a=p.sum(axis=1)@np.sin(angles)
        current_b=p.sum(axis=0)@np.sin(angles)
        assert abs(current_a+current_b)<1e-12
        return p,float(current_a-current_b)

    assert np.isclose((sorted_source(-1,1)[0]*delta).sum(),lo)
    assert np.isclose((sorted_source(1,1)[0]*delta).sum(),hi)
    examples=[]
    for sign in (-1,0,1):
        p,skew=sorted_source(sign,.5)
        assert p.min()>0
        de=(p*delta).sum()
        c=w@np.cos(angles)
        assert abs(de-(2*c*(1-a.real)+a.imag*skew))<1e-12
        examples.append({"sorting_sign":sign,"positive_min_probability":rounded(p.min()),
                         "signed_sine_difference":rounded(skew),"kinetic_change_per_hit_in_K":rounded(de)})

    mismatched=[]
    for diff in (0.0,0.05,0.2):
        ja,jb=(1+diff)/2,(1-diff)/2
        step,ener,_=heat_operator(n,ja,jb,1)
        quanta=np.array([ener[k,(4-k)%n] for k in range(n)])
        probs=np.exp(-quanta/theta)
        probs/=probs.sum()
        measured=probs@np.array([step[k,(4-k)%n] for k in range(n)])
        predicted=2*diff*(probs@np.cos(angles))*(1-a.real)
        assert abs(measured-predicted)<1e-12
        mismatched.append({"abs_J_difference_over_K":diff,"conditional_gain_over_K":rounded(measured)})

    # 0,4 with third identical at 4 satisfies total quasimomentum modulo eight.
    assert np.isclose(2*e[4],4) and (4+4)%8==0
    for r in range(8):
        assert (r+(4-r)%8)%8==4 and abs(energies[r,(4-r)%8]-2)<1e-12
    assert abs(2*energies[1,0]-round(2*energies[1,0]))>.1
    return {"L":n,"kBT_over_K":theta,"JA_over_K":.5,"JB_over_K":.5,
            "fixed_joint_HA_HB_and_total_momentum_bins":len(groups),
            "kinetic_change_per_hit_full_compatible_range_in_K":[rounded(lo),rounded(hi)],
            "strict_positive_sources":examples,"Kpi_energy_change_for_all_states":0,
            "unequal_hopping_Kpi_conditional_Gibbs":mismatched,
            "locked_preparation":{"half_K_units_to_prepare_two_ring_plus_spectator":8,
                                  "fair_bits_for_eight_equal_relative_momenta":3},
            "unreachable_example_from_cold_with_only_half_K_ladder_and_closed_other_channels":
                {"momenta":[1,0],"energy_over_K":rounded(energies[1,0])}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if cli.parse_args().check:
        if raw!=target.read_bytes():
            raise ValueError("sector, joint thermometer or heat-current bound changed")
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
