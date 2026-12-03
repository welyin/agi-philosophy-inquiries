"""Finite angular-momentum reservoir tests for the unknown-axis spin engine."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def binary_entropy(p):
    return -sum(x*math.log(x) for x in (p,1-p) if x>0)


def phi(u):
    return math.log(2)-binary_entropy((1+u)/2)


def exact_casimir(n,u):
    p=(1+u)/2
    total=moment=0.0
    for k in range(n//2+1):
        j=n/2-k
        mult=math.comb(n,k)-(math.comb(n,k-1) if k else 0)
        weight=mult*sum(p**h*(1-p)**(n-h) for h in range(k,n-k+1))
        total+=weight
        moment+=j*(j+1)*weight
    assert abs(total-1)<1e-10
    return moment


def run():
    u=math.sqrt(8/9)
    sizes=[]
    n=24
    bare=phi(u)
    for M in [0,1,12,24,48,96,240]:
        c=M/n
        simple=bare-phi(max(0,u-c))
        slots=bare-(1+c)*phi(u/(1+c))
        assert -1e-12<=slots<=simple+1e-12
        sizes.append({"M":M,"only_total_capacity_per_target_in_kT":round(simple,10),
                      "initial_flat_degenerate_spin_slots_per_target_in_kT":round(slots,10)})
    initial=exact_casimir(n,u)
    end=exact_casimir(n,0)
    delta=n*(n-1)*u*u/4
    assert abs(initial-end-delta)<1e-10
    M=24
    V0=3*M/4
    Vmin=max(0,math.sqrt(initial+V0)-math.sqrt(end))**2
    pairs=M*(M-1)/2
    unchanged_needed=(delta**2)/(3*end)
    assert abs(unchanged_needed - n*(n-1)**2*u**4/36)<1e-9
    return {"round":2548,"input_n":n,"u":round(u,11),"ideal_per_spin_in_kT":round(bare,11),
            "finite_angular_reservoirs":sizes,"full_initial_target_Casimir":round(initial,10),
            "fully_depolarized_target_Casimir":round(end,10),"example_bath_size":M,"initial_bath_Casimir":V0,
            "bath_Casimir_final_min_if_target_depolarized":round(Vmin,10),
            "random_bath_pair_swap_increase_min":round((Vmin-V0)/pairs,10),
            "necessary_M_if_final_both_marginals_exactly_flat":math.ceil(unchanged_needed)}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    body=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8-sig"))!=result:
            raise SystemExit("2548 independent mismatch")
    else:
        path.write_bytes(body)
    print("2548 independent",hashlib.sha256(body).hexdigest()[:12])
