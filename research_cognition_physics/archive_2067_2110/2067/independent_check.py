"""Which heat source crossed: matched matter tags and a finite one-source reference."""
import argparse
from fractions import Fraction as F
from functools import reduce
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def as_vector(factors):
    return reduce(np.kron, factors)


def swap(n, i, j):
    tensor = np.eye(2**n).reshape((2,)*n+(2**n,))
    return tensor.swapaxes(i,j).reshape(2**n,2**n)


def twirled_signal(n, overlap_squared):
    # Euler-angle Haar integration. First azimuth dephases 0 and 1 excitations.
    # Integrate Ry(beta), then average the second azimuth by its exact number blocks.
    zero,one=np.eye(2)
    basis_weights=np.array([i.bit_count() for i in range(2**n)])
    blocks=(basis_weights[:,None]==basis_weights[None,:])
    rho=[np.zeros((2**n,2**n)) for _ in range(2)]
    nodes,weights=np.polynomial.legendre.leggauss(n+2)
    for node,weight in zip(nodes,weights):
        c,s=sqrt((1+node)/2),sqrt((1-node)/2)
        rotation=np.array([[c,-s],[s,c]])
        u=rotation@zero
        perpendicular=rotation@one
        all_low=as_vector([u]*n)
        for index in (0,1):
            labels=[u]*n
            labels[index]=perpendicular
            excited=as_vector(labels)
            mixture=overlap_squared*np.outer(all_low,all_low)+(1-overlap_squared)*np.outer(excited,excited)
            rho[index]+=(weight/2)*blocks*mixture
    assert all(abs(np.trace(mat)-1)<1e-12 for mat in rho)
    return rho[0]-rho[1]


def finite_reference(m, c2):
    n=m+2
    diff=twirled_signal(n,c2)
    trace_distance=np.abs(np.linalg.eigvalsh(diff)).sum()/2
    expected=(1-c2)*sqrt(m/n)
    assert abs(trace_distance-expected)<1e-12
    if m:
        contrast=sum(swap(n,1,k)-swap(n,0,k) for k in range(2,n))
        eig,vec=np.linalg.eigh(contrast)
        decision=(vec*np.sign(np.where(abs(eig)<1e-9,0,eig)))@vec.T
        assert abs(abs(np.trace(decision@diff))/2-expected)<1e-12
    return {"reference_copies":m,"trace_distance":round(expected,12),
            "best_equal_prior_success":round((1+expected)/2,12)}


def calculate():
    previous=json.loads((HERE.parent/"../archive_2034_2066/2066/independent_results.json").read_bytes())
    law={key:F(value) for key,value in previous["nonzero_J"]["conditional_path_law_a_b"].items()}
    assert law["01"]==law["10"]==F(1680,63067) and sum(law.values())==1
    overlap=F(1,2)
    low=np.array([1.,0.])
    high=np.sqrt([float(overlap),float(1-overlap)])
    vectors=[low,high]
    antisymmetric=(np.eye(4)-swap(2,0,1))/2
    heat_nonzero_flag=F(0)
    signed_overlap=F(0)
    for word,p in law.items():
        a,b=map(int,word)
        pair=as_vector([vectors[a],vectors[b]])
        neg=F(int(a!=b))*(1-overlap)/2
        assert abs(pair@antisymmetric@pair-float(neg))<1e-12
        heat_nonzero_flag+=p*neg
        # Choose one of the two ports, always fairly, before seeing the thermal audit.
        tag_score=F(0)
        for side,marker in enumerate((a,b)):
            pair=as_vector([vectors[marker],low])
            response=(1-overlap)*marker/2
            assert abs(pair@antisymmetric@pair-float(response))<1e-12
            tag_score+=F(1 if side==0 else -1,2)*response
        signed_overlap+=p*(a-b)*tag_score
    assert heat_nonzero_flag==F(840,63067) and signed_overlap==F(420,63067)
    rows=[finite_reference(m,float(overlap)) for m in range(5)]
    for c2 in [0, .19, .88, 1]:
        for m in [0,1,3]:
            finite_reference(m,c2)
    return {"squared_low_high_overlap":str(overlap),
            "prob_exchange_minus_given_2066_accepted":str(heat_nonzero_flag),
            "prob_exchange_minus_given_heat_nonzero":str((1-overlap)/2),
            "heat_sign_times_random_single_swap_score_given_2066_accepted":str(signed_overlap),
            "same_score_after_independent_repairing":0,
            "separating_absolute_error_per_competitor":str(signed_overlap/2),
            "random_single_swap_success_given_nonzero":str((1+(1-overlap)/2)/2),
            "collectively_invariant_readout":rows,
            "unlimited_low_samples_success_limit":float(1-overlap/2),
            "both_material_orientations_known_success":round((1+sqrt(1-float(overlap)**2))/2,12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if args.check:
        if data!=path.read_bytes():
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print("2067 physical receipt orientation",hashlib.sha256(data).hexdigest()[:12])
