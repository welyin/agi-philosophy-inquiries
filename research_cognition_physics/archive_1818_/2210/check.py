"""Reconstruct the spin-2 collision vertex and test which pair channel is inferable."""
import argparse
from fractions import Fraction as F
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def bare(lengths):
    a,b,c=lengths
    return -7*a-5*b+12*c, -7*a+5*b+2*c, 7*a-10*b+3*c


def strengths(lengths):
    v,w,z=bare(lengths)
    assert 2*z==v-3*w
    return [F(2*v*v,35**2),F(4*w*w,35**2),F(2*z*z,35**2)]


def spin_h(lengths):
    # Construct F^2=(f1+f2)^2 in the full M=0 ordered m,-m basis.
    m=np.arange(-2,3)
    f2=np.diag((12-2*m*m).astype(float))
    for i in range(4):
        f2[i+1,i]=f2[i,i+1]=6-m[i]*(m[i]+1)
    basis=np.zeros((5,3))
    basis[2,0]=1.
    for j in (1,2):
        basis[2-j,j]=basis[2+j,j]=1/sqrt(2)
    eig,v=np.linalg.eigh(basis.T@f2@basis)
    assert np.allclose(eig,[0,6,20])
    return (v*np.asarray(lengths,dtype=float))@v.T


def exact_time(h,t,input_state):
    e,v=np.linalg.eigh(h)
    return np.abs(v@(np.exp(-1j*t*e)*v[input_state,:]))**2


def calculate():
    rows=CFG["s_wave_scattering_lengths_theory_atomic_units"]
    center=[F(rows[k][0]) for k in ("F0","F2","F4")]
    rect=[(a-F(rows[k][1]),a+F(rows[k][1])) for k,a in zip(("F0","F2","F4"),center)]
    v,w,_=bare(center)
    # Keep F=4 fixed, retain v and reverse w.
    fourth=center[2]
    alt=[fourth-(v-w)/14,fourth+(-w-v)/10,fourth]
    gain1,gain2=strengths(center),strengths(alt)
    assert gain1[:2]==gain2[:2]
    shifts=[k*CFG["field_G"]**2 for k in CFG["quadratic_pair_shift_Hz_per_G2"]]
    assert abs(shifts[1]/shifts[0]-4)<1e-12
    def receipt(g):
        c01,c12,c02=g
        return {"C01_over_C12":float(c01/c12),"C02_over_C01":float(c02/c01),
                "exit_fraction_endpoint2":float(c02/(c01+c02)),
                "mean_bare_internal_Hz_per_exit":shifts[0]*float((c01+4*c02)/(c01+c02))}
    for lengths in (center,alt):
        mat=spin_h(lengths)
        actual=[mat[0,1],mat[1,2],mat[0,2]]
        assert np.allclose(np.square(actual),list(map(float,strengths(lengths))))
        assert abs(actual[2]-actual[0]/2+3*actual[1]/(2*sqrt(2)))<1e-10
    corners=[bare(p) for p in itertools.product(*rect)]
    assert min(q[0] for q in corners)>0 and min(q[1] for q in corners)>0
    ratios=[F(q[2],q[0]) for q in corners]
    assert min(ratios)<0<max(ratios)
    max02=max(r*r for r in ratios)
    # Exact finite spin-only pulse, with the participating energy spread normalized to 1.
    # Common offset divided out, same physical time normalization for the two candidates.
    # Optional diagonal Zeeman and trap dynamics belong to the stated prospective extension.
    mats=[spin_h(x) for x in (center,alt)]
    bandwidth=max(np.ptp(np.linalg.eigvalsh(mat)) for mat in mats)/2
    pulse={}
    for label,h in zip(("small","large"),mats):
        h=(h-np.eye(3)*((np.linalg.eigvalsh(h)[0]+np.linalg.eigvalsh(h)[-1])/2))/bandwidth
        vals=[]
        for t in CFG["illustrative_u"]:
            p=exact_time(h,t,0)
            assert all(abs(sqrt(p[j])-t*abs(h[j,0]))<=t*t/2+1e-12 for j in (1,2))
            vals.append(float(p[2]/(p[1]+p[2])))
        pulse[label]=vals
    var,dvar=CFG["counting"]["number_variance"]
    db,_=CFG["counting"]["squeezing_db_below_shot_noise"]
    c=CFG["Boltzmann_J_per_K"]
    return {"conditional_two_target_raw_frequency":{"from_variance":1-4*var,
        "one_printed_width":[1-4*(var+dvar),1-4*(var-dvar)],
        "consistent_from_squeezing_db":1-2*10**(-db/10),
        "same_sign_plus_response_artifact_budget_for_iid_exclusion_one_width":1-4*(var+dvar)-.5},
        "real_pair_bare_costs_at_8p5G":{"Hz":shifts,"uK":[1e6*CFG["Planck_Js"]*nu/c for nu in shifts]},
        "short_time_single_common_radial_factor":{"theoretical_center":receipt(gain1),
            "same_training_strengths_other_phase":receipt(gain2),
            "competing_scattering_lengths_atomic_units":list(map(float,alt)),
            "theory_one_width_rectangle_C02_over_C01":[0.,float(max02)],
            "theory_one_width_rectangle_max_energy_Hz_per_exit":shifts[0]*float((1+4*max02)/(1+max02)),
            "real_radial_vector_interval_C02_over_C01":[float(gain1[2]/gain1[0]),float(gain2[2]/gain2[0])]},
        "finite_spin_only_separate_example_exit2_fraction":pulse}


def freeze(value):
    if isinstance(value,float):
        return float(format(value,'.11g'))
    if isinstance(value,dict):
        return {key:freeze(v) for key,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [freeze(v) for v in value]
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    results=freeze(calculate())
    if parser.parse_args().check:
        assert results==json.loads((HERE/"results.json").read_bytes())
        print("2210 verified spin-2 channel identity, conditional pair receipts, and energy holdout")
    else:
        print(json.dumps(results,indent=2,sort_keys=True))
