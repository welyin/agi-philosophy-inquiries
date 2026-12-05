"""Finite stock, reversible boundary contacts, and return to the actual preparation family."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.json"


def read(path):
    return json.loads(path.read_bytes())


def count_ensemble(n, active, k):
    if active == n:
        return math.comb(n, k)
    assert active*2 == n and k > n//4
    return 2*(n-1)*math.comb(active, k)


def sector_solution(n, active, k, leg_accept, tolerance):
    up = leg_accept*F(k,n)
    down = leg_accept*F(2,5)*F(active-k+1,n)
    limit = up/(up+down)
    eig = abs(1-up-down)
    mixing_steps = math.ceil(math.log(tolerance/max(limit,1-limit))/math.log(eig))
    d4 = 2*count_ensemble(n,active,k)
    d6 = 5*count_ensemble(n,active,k-1)
    assert limit == F(d6,d4+d6)
    assert eig**mixing_steps*max(limit,1-limit) <= tolerance
    assert eig**(mixing_steps-1)*max(limit,1-limit) > tolerance
    return {"stationary_six":str(limit),"stationary_six_decimal": round(float(limit),9),
            "area_mean_in_a":round(4 + 2*float(limit),9),
            "up_including_preparation_idles":str(up),"down_including_preparation_idles":str(down),
            "worst_initial_steps_to_tolerance":mixing_steps,
            "stock_entropy_change_on_energy_delivery_nats":round(math.log(F(d6*2,d4*5)),10)}


def finite_sector_test(n=16):
    # Exactly enumerate sparse preparations and every address, including all leaks.
    h = n//2
    k = h-1
    planes = [sum(1<<x for x in range(n) if (x & normal).bit_count()%2 == offset)
              for normal in range(1,n) for offset in (0,1)]
    def states(holes):
        values = {}
        for plane in planes:
            sites = [i for i in range(n) if plane & (1<<i)]
            for deleted in itertools.combinations(sites,holes):
                state = plane - sum(1<<i for i in deleted)
                assert state not in values
                values[state]=plane
        return values
    upper, lower = states(1), states(2)
    incoming = {state:0 for state in lower}
    for state in upper:
        for site in range(n):
            if state & (1<<site):
                incoming[state ^ (1<<site)]+=1
    assert set(incoming.values())=={2} and sum(incoming.values())==len(upper)*k
    for state, plane in lower.items():
        returned = leaked = 0
        for site in range(n):
            if not state & (1<<site):
                new = state | (1<<site)
                if new in upper:
                    assert upper[new] == plane
                    returned+=1
                else:
                    leaked+=1
        assert (returned, leaked)==(2,n-h)
    for collection, pop in ((upper,k),(lower,k-1)):
        for sites in itertools.combinations(range(n),3):
            for pattern in itertools.product((0,1),repeat=3):
                hits = sum(all(s>>i & 1 == value for i,value in zip(sites,pattern))
                           for s in collection)
                assert F(hits,len(collection))==F(math.comb(n-3,pop-sum(pattern)),math.comb(n,pop))
    return {"sites":n,"upper_preparations":len(upper),"lower_preparations":len(lower),
            "recharge_addresses_returning":2,"recharge_addresses_leaking":n-h}


def compute():
    settings=read(HERE/"inputs.json")
    material=read(HERE/settings["material"])["known_stock"]
    n,k=material["N"],material["K"]
    h=n//2
    cost=read(HERE/settings["energy_reference"])["gap_KG"]
    old_path=HERE/settings["boundary_code"]
    old=runpy.run_path(str(old_path))
    old_cfg=read(HERE/settings["boundary_inputs"])
    spin=runpy.run_path(str(old_path.parent/old_cfg["previous_boundary_code"]))
    maps=old["embed_pairs"](spin)
    star=[v for label,v in maps.items() if old_cfg["star_center_zero_based"] in label]
    mean=sum(v@v.T.conj() for v in star)/len(star)
    np.testing.assert_allclose(mean, .4*np.eye(5),atol=1e-12)
    for v in star:
        unitary=old["contact"](v,math.pi/2)
        np.testing.assert_allclose(unitary.conj().T@unitary,np.eye(14),atol=1e-12)
    accept=1-F(3,8)**settings["max_leg_draws"]
    tol=settings["target_area_sector_total_variation"]
    f=sector_solution(n,n,k,accept,tol)
    s=sector_solution(n,h,k,accept,tol)
    def at_least_four(rate):
        rate = F(rate)
        return 1-sum(math.comb(64,j)*rate**j*(1-rate)**(64-j) for j in range(4))
    full_false_guard = 1-at_least_four(f["down_including_preparation_idles"])
    guarded_false_full = at_least_four(s["down_including_preparation_idles"])
    return {"N":n,"K":k,"gap_KG":cost,"star_legs":len(star),"leg_choice_accept":str(accept),
            "full_unguarded":f,"sparse_with_physical_guard":s,
            "sparse_unguarded_stationary_six":f["stationary_six"],
            "reversed_gross_success_addresses":n-k+1,
            "reversed_same_family_success_addresses":h-k+1,
            "same_family_given_actual_reverse":str(F(h-k+1,n-k+1)),
            "unconditional_leak_given_start_at_six_full_star_before_idles":str(F(2,5)*F(n-h,n)),
            "delta_area_stationary_from_guard_in_area_units":round(s["area_mean_in_a"]-f["area_mean_in_a"],8),
            "beta_finite_full_KG":round(math.log((n-k+1)/k)/cost,8),
            "beta_finite_restricted_KG":round(math.log((h-k+1)/k)/cost,8),
            "64_independent_six_preparations_declare_unguarded_from_four_downward":
                {"miss_unguarded":float(full_false_guard),"misclassify_guarded":float(guarded_false_full)},
            "enumerated_control":finite_sector_test()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    if args.check:
        assert result==read(OUT), "1877 primary results disagree"
        print("1877 verified",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
