"""Exact noisy fusion differences on the symmetric axes, with finite stock and energy ranges."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import ceil, comb, log, log1p
from pathlib import Path


HERE = Path(__file__).resolve().parent


def dim(p, q):
    return (p + 1) * (q + 1) * (p + q + 2) // 2


def invariants(p, q):
    return (F(p*p+p*q+q*q+3*(p+q),4),
            F((p-q)*(2*p+q+3)*(p+2*q+3),20))


def children(p, q, conjugate):
    if conjugate:
        return [(b,a) for a,b in children(q,p,False)]
    return [(a,b) for a,b in ((p+1,q),(p-1,q+1),(p,q-1)) if min(a,b)>=0]


def drift(energy, p, q, conjugate):
    return sum(F(dim(a,b),3*dim(p,q))*energy(a,b)
               for a,b in children(p,q,conjugate)) - energy(p,q)


def layers(depth):
    return [(p,s-p) for s in range(depth+1) for p in range(s+1)]


def casimir_energy(even, odd):
    def energy(p, q):
        quadratic, cubic = invariants(p,q)
        return even*quadratic + odd*cubic
    return energy


def calculate():
    # Match the round's units Q(3)=D(3)=1, D(bar3)=-1.
    inputs = json.loads((HERE/"inputs.json").read_bytes())
    assert inputs["round"] == 2340 and inputs["vacuum_energy"] == 0
    depth, eps, endpoint_error = 10, F(1,100), F(1,50)
    even = F(1)
    odd_at_floor = F(5,2*depth+3)
    nominal_odd = odd_at_floor+eps
    true = casimir_energy(even,odd_at_floor)
    nominal = casimir_energy(even,nominal_odd)
    for p,q in layers(depth-1):
        for conjugate in (False,True):
            sign = -1 if conjugate else 1
            assert drift(true,p,q,conjugate)-(even+sign*nominal_odd) == -sign*eps
    energy_minimum = min(true(p,q) for p,q in layers(depth))
    assert energy_minimum == true(0,depth) == 0
    _,axis_cubic = invariants(depth,0)
    assert nominal(depth,0)-true(depth,0) == eps*axis_cubic
    assert true(depth,0)-true(0,depth) == 2*odd_at_floor*axis_cubic

    # Generic state function, deliberately not in the polynomial ansatz.
    def arbitrary(p,q):
        return F((7*p*p+11*q+5*p*q)%17,41)
    def u(n):
        return dim(n,0)*arbitrary(n,0) if n>=0 else 0
    signed_axis = {}
    for n in range(1,25):
        forward = dim(n-1,0)*drift(arbitrary,n-1,0,False)
        back = dim(n-2,0)*drift(arbitrary,n-2,0,True) if n>=2 else 0
        signed_axis[n] = 3*(forward-back)
        assert u(n)-3*u(n-1)+3*u(n-2)-u(n-3) == signed_axis[n]
        assert u(n)==sum(comb(n-j+2,2)*signed_axis[j] for j in range(1,n+1))
        c = F(3*(comb(n+4,5)+comb(n+3,5)),dim(n,0))
        assert c==invariants(n,0)[1]

    def unseen(p,q):
        return true(p,q) + 50*int((p,q)==(depth+1,0))
    for p,q in layers(depth-1):
        for conjugate in (False,True):
            assert drift(unseen,p,q,conjugate)==drift(true,p,q,conjugate)
    rows=[]
    for n in (4,10,20,24):
        _,cubic=invariants(n,0)
        acceptance=F(dim(n,0),3**n)
        stocks=ceil(log(.025)/log1p(-float(acceptance)))
        rows.append({"depth":n,"abs_odd_bound_given_floor_vacuum":str(F(5,2*n+3)+eps),
                     "max_single_axis_deviation":str(eps*cubic),
                     "odd_estimate_uncertainty":str(eps+endpoint_error/cubic),
                     "axis_branch_probability":str(acceptance),
                     "iid_complete_starts_each_orientation_for_union95_at_least_one":stocks})
    adverse_bound=casimir_energy(even,F(3,10))(0,depth)+eps*axis_cubic
    assert adverse_bound<0
    return {"round":2340,"calibration":{"even":str(even),"eps":str(eps),
                "energy_error_per_endpoint":str(endpoint_error),"energy_floor_relative_to_vacuum":"0"},
            "finite_sharpness_example":{"depth":depth,"cubic_axis":str(axis_cubic),
                "actual_odd":str(odd_at_floor),"nominal_odd":str(nominal_odd),
                "minimum_of_entire_finite_spectrum":str(energy_minimum),
                "observed_mean_residual_forward_reverse":[str(-eps),str(eps)],
                "nominal_odd_three_tenths_adverse_axis_upper_energy":str(adverse_bound)},
            "certificates":rows,"unknown_state_function_backward_differences_verified_up_to":24,
            "unseen_next_layer_bump":50,"new_measurement":False,"additional_adopted_axioms":0}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("2340 independent mismatch")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2340 independent",sha256(raw).hexdigest()[:12])
