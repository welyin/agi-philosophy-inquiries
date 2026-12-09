"""Standard Z3 embedding with exact integer E8 weights and low-energy readouts."""
import argparse
from collections import Counter
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def twice_e8_roots():
    roots=[]
    for i,j in itertools.combinations(range(8),2):
        for a,b in itertools.product((-2,2),repeat=2):
            p=np.zeros(8,dtype=int)
            p[i],p[j]=a,b
            roots.append(p)
    roots.extend(np.array(s) for s in itertools.product((-1,1),repeat=8) if s.count(-1)%2==0)
    return np.array(roots)


def group_orbit(weights, roots):
    """Check a complete Weyl orbit on momenta stored in units 1/6."""
    allowed=set(map(tuple,weights))
    start=next(iter(allowed))
    found={start}
    pending=[np.array(start)]
    while pending:
        y=pending.pop()
        for r in roots:   # r=2*root, length^2=8
            numer=(y@r)*r
            assert all(numer%4==0)
            new=tuple(y-numer//4)
            assert new in allowed
            if new not in found:
                found.add(new)
                pending.append(np.array(new))
    return len(found)


def q_trace(weights):
    h=np.array([1,1,-2,0,0,0,0,0],dtype=int)
    charges=(weights@h)//6
    assert np.all(weights@h==6*charges)
    return int(sum(charges**3))


def compute(c):
    roots=twice_e8_roots()
    h=np.array([1,1,-2,0,0,0,0,0],dtype=int)
    grades=(roots@h)%6
    unbroken=roots[grades==0]
    in_e=np.all(unbroken[:,:3]==unbroken[:,:1],axis=1)
    e6=unbroken[in_e]
    a2=unbroken[~in_e]
    assert len(roots)==240 and (len(e6),len(a2))==(72,6)
    assert not np.any(e6@a2.T)
    # Grade +1/3 on a root. Triple of internal complex directions.
    matter=3*roots[grades==2]
    assert group_orbit(matter,unbroken)==81
    # norm bound |P|<=sqrt(4/3)+sqrt(2/3)<2 allows P=0 or a root.
    shifted=3*np.vstack((np.zeros(8,dtype=int),roots))+2*h
    norms=np.sum(shifted*shifted,axis=1)
    no_osc=shifted[norms==48]
    one_osc=shifted[norms==24]
    assert group_orbit(no_osc,unbroken)==27 and group_orbit(one_osc,unbroken)==3
    assert np.all(no_osc@a2.T==0) and np.all(one_osc@e6.T==0)
    assert np.all((no_osc@h)%18==0) and np.all((one_osc@h+6)%18==0)
    projected=matter.copy()
    projected[:,:3]=matter[:,:3].sum(axis=1)[:,None]//3
    assert set(map(tuple,projected))==set(map(tuple,no_osc))
    assert not (set(map(tuple,-projected)) & set(map(tuple,no_osc)))
    rotation=np.array([[0,-1],[1,-1]])
    fixed=round(np.linalg.det(np.eye(2)-rotation))**3
    assert fixed==27
    cubic_u,cubic_t=3*q_trace(matter),fixed*3*q_trace(one_osc)
    assert cubic_u==-486 and cubic_t==486
    # From a normalized Cartan (any one length-squared-two root),
    # Tr_rep(H^2)/Tr_adj(H^2) is the ratio of the Dynkin indices.
    def index_from_weight(weights,group,dual_coxeter):
        axis=group[0]  # doubled so dot of a physical weight with H is (w6.r2)/12
        return F(dual_coxeter*int(sum((weights@axis)**2)),
                 int(sum(((3*group)@axis)**2)))
    spectra=[(3,matter),(fixed,no_osc),(3*fixed,one_osc)]
    sums=[sum(n*index_from_weight(w,group,hv) for n,w in spectra)
          for group,hv in [(e6,12),(a2,3)]]
    beta=[int(sums[0]-36),int(sums[1]-9),-90]
    assert beta==[72,72,-90]
    min_pairs=next(k for k in range(int(sums[1])+1) if beta[1]-k<0)
    inverse=c["reference_inverse_common_coupling_benchmark"]
    f=c["probe_scale_ratio_to_matching"]
    inv_q=[inverse+b*math.log(1/f)/(2*math.pi) for b in beta]
    (q1,a1,e1),(q2,a2obs,e2)=c["cms_inputs_Q_GeV_alpha_and_total_width"]
    def extrapolate(a):
        return 1/(1/a-beta[1]*math.log(q2/q1)/(2*math.pi))
    c2_27=F(78*3,27)
    c2_3=F(8,6)
    x=c["soft_spectral_benchmark_alpha_prime_P_squared"]
    # Near-forward limit of soft gauge / one tensor polarization.
    return {"E8_root_grade_counts":dict(sorted(Counter(map(int,grades)).items())),
            "root_counts_E6_A2":list(map(len,(e6,a2))),"fixed_points":fixed,
            "orbits_untwisted_per_plane_twisted_zero_and_one_osc":list(map(len,(matter,no_osc,one_osc))),
            "horizontal_cartan_cubic_traces_untwisted_twisted":[cubic_u,cubic_t],
            "matter_indices_E6_A2":[int(v) for v in sums],"one_loop_b_E6_A2_E8":beta,
            "inverse_alpha_at_half_scale":[round(v,9) for v in inv_q],
            "hidden_pole_scale_over_M_formal":round(math.exp(-2*math.pi*inverse/90),9),
            "fewest_three_antithree_pairs_to_remove_for_b_negative":min_pairs,
            "cms_hypothetical_SU3_alpha_at_664_from_474":round(extrapolate(a1),9),
            "cms_hypothetical_input_band":[round(extrapolate(a1-e1),9),round(extrapolate(a1+e1),9)],
            "cms_held_band":[round(a2obs-e2,9),round(a2obs+e2,9)],
            "same_untwisted_particle_soft_E6_over_SU3_rate":float(c2_27/c2_3),
            "forward_limit_soft_E6_to_tensor_and_SU3_to_tensor":[round(float(a)/(2*x),9) for a in (c2_27,c2_3)],
            "twisted_E6_singlet_under_SU3_soft_SU3_rate":0}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=HERE/"results.json"
    result=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    result=json.loads(json.dumps(result))
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("3160 results differ")
        print("3160 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
