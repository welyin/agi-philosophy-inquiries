"""Pairwise data and sharp triple-conditioned same-material return in two exchange sectors."""

import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(left,right):
    np.testing.assert_allclose(left,right,atol=2e-12,rtol=0)


def calculate():
    raw=runpy.run_path(str(HERE.parent/"2009"/"independent_check.py"))
    pair=raw["block"](raw["prepared_leaf_pairs"](1)[0],1)
    h=F(9,64)
    close(np.linalg.norm(pair)**4,float(h))
    bell=np.kron(pair,pair)/np.linalg.norm(pair)**2
    omega=bell.reshape(-1)
    old=runpy.run_path(str(HERE.parent/"2013"/"independent_check.py"))
    dims=(6,3)
    hit=[]
    for s,(d,basis) in enumerate(zip(dims,old["BASES"])):
        close(basis.T@basis,np.eye(d))
        # Two actually separable sources AR and BT each supply a maximally entangled pair.
        # T purifies a uniformly selected backup in the same sector.
        initial=np.einsum("ar,bt->arbt",np.eye(d),np.eye(d))/d
        swapped=initial.transpose(2,1,0,3)
        probs=[]
        for state in (initial,swapped):
            matrix=state.reshape(d*d,d*d)
            rho=matrix@matrix.conj().T
            # Conditionally accepted, the inverse two-root effect is h |Omega_9><Omega_9|.
            embedded=np.kron(basis,basis)@rho@np.kron(basis,basis).T
            probs.append(float(h)*np.vdot(omega,embedded@omega).real)
        c=h*F(d,9)
        close(probs,[float(c),float(c/d**2)])
        hit.append((c,c/d**2))
    sector=(F(2,3),F(1,3))
    weights=[[sector[s]*(F(3,4) if s==x else F(1,4)) for x in range(2)] for s in range(2)]
    leverage=[good-bad for good,bad in hit]
    cap=min(weights[s][x]*leverage[s]/2 for s,x in itertools.product(range(2),repeat=2))
    assert cap==F(1,576)
    rows={}
    compare=[]
    for name,t in (("A",cap),("B",-cap)):
        hold=[[F(1,2)+(-1)**(s+x)*t/(weights[s][x]*leverage[s]) for x in range(2)] for s in range(2)]
        joint=[[h*weights[s][x]*(bad+leverage[s]*hold[s][x]) for x in range(2)]
               for s,(_,bad) in enumerate(hit)]
        for s in range(2):
            assert sum(weights[s][x]*hold[s][x] for x in range(2))==sector[s]/2
            for x in range(2):
                assert 0<=hold[s][x]<=1 and (210*hold[s][x]).denominator==1
        sums_s=list(map(sum,joint))
        sums_x=list(map(sum,zip(*joint)))
        compare.append((sums_s,sums_x))
        target=joint[1][0]
        rows[name]={"keep_probability_by_sector_work":[list(map(str,row)) for row in hold],
                    "same_original_two_words_hit_per_two_business_roots":[list(map(str,row)) for row in joint],
                    "hit_joint_sector":list(map(str,sums_s)),"hit_joint_work":list(map(str,sums_x)),
                    "target_conditional_hit":str(target/(h*weights[1][0]))}
    assert compare[0]==compare[1]
    assert [rows[x]["same_original_two_words_hit_per_two_business_roots"][1][0] for x in rows]==["1/16384","9/16384"]
    availability=json.loads((HERE.parent/"2015"/"results.json").read_bytes())["per_two_roots"]["each_of_nine_in_randomized_uniform_menu"]
    close(availability,1/128)
    backup_qualification=F(6,128)*F(3,128)
    return {"round":2017, "work_inputs":[1,1],"work_outputs":[[2,0],[0,2]],
            "original_two_root_acceptance":str(h),
            "sector_work_given_source":[list(map(str,row)) for row in weights],
            "physical_rejoin_given_sector_keep_replace":[list(map(str,row)) for row in hit],
            "sharp_parameter_abs_max":str(cap),"models":rows,
            "blind_target_absolute_separation_per_original_business_root_pair":str(F(1,2048)),
            "attempt_all_spare_banks_before_business":str(backup_qualification),
            "one_bounded_ticket_pass":str(F(210,256)),
            "separation_per_six_roots_with_single_ticket":str(backup_qualification*F(210,256)/2048)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    out=calculate()
    path=HERE/"independent_results.json"
    data=json.dumps(out,indent=2,ensure_ascii=False)+"\n"
    if check:
        assert json.loads(path.read_bytes())==out,"stored independent result changed"
    else:
        path.write_bytes(data.encode())
    print("2017 independent",hashlib.sha256(data.encode()).hexdigest()[:12])
