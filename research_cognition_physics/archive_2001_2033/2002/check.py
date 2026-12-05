"""Blind preload contrasts of real heat/work swaps in two static shells."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def old_material(cfg):
    old_tree = runpy.run_path(str(HERE / cfg["tree_channel"]))
    original = old_tree["calculate"](json.loads((HERE / cfg["tree_inputs"]).read_bytes()))
    old_rate = original["identical_one_link_calibrations_and_all_received_word_laws"]["at_most_one"]
    q = Q(cfg["probability_one_wrong_frame_per_tree"])
    assert Q(old_rate["Bell_fidelity"]) == 1-q
    old = runpy.run_path(str(HERE / cfg["thermal_gate"]))
    gate = old["energy_gate"](5)
    h = old["H"]
    weights = [Q(9,16), Q(3,16), Q(3,16), Q(1,16)]
    for original_bit,guess,initial in product(range(2),range(2),range(4)):
        wrong=original_bit^guess
        difference=(original_bit-guess)%3
        basis = np.ravel_multi_index((difference,initial,2),(4,4,5))
        pointer, bath, work = np.unravel_index(np.argmax(gate[:,basis]),(4,4,5))
        assert (pointer,bath,h[bath],work) == (initial,difference,wrong,2+h[initial]-wrong)
    assert sum(p*int(a) for p,a in zip(weights,h)) == Q(1,2)
    return original["original_birth_window_and_tree_branches_checked"]


def distributions(k, q, contamination):
    words = list(product((0,1),repeat=k))
    independent = {w:q**sum(w)*(1-q)**(k-sum(w)) for w in words}
    shared = {w: (1-q if not any(w) else q if all(w) else 0) for w in words}
    pair = []
    for parity in (0,1):
        dist = dict.fromkeys(words,Q(0))
        for immune in range(k):
            allowed = [w for w in words if w[immune]==0 and sum(w)%2==parity]
            for w in allowed:
                dist[w] += (1-contamination)/(len(allowed)*k)
        dist[(1,)*k] += contamination
        pair.append(dist)
    distributions = dict(zip(("independent","shared","even_three","odd_three"),
                             (independent,shared,*pair)))
    for dist in distributions.values():
        assert sum(dist.values()) == 1
        for j in range(k):
            assert sum(p*w[j] for w,p in dist.items()) == q
    return distributions


def bell_tests(dist, k):
    results = []
    for order in (1,2,3):
        success = [sum(p for w,p in dist.items() if all(w[j]==0 for j in subset))
                   for subset in combinations(range(k),order)]
        assert len(set(success)) == 1
        combinatorial = sum(p*Q(comb(k-sum(w),order),comb(k,order)) for w,p in dist.items())
        assert combinatorial == success[0]
        results.append(success[0])
    return results


def calculate(cfg):
    checked = old_material(cfg)
    shell = runpy.run_path(str(HERE / cfg["static_shell"]))["shell"]
    g = {key:Q(v) for key,v in cfg["geometry_lengths_in_independent_unit_L0"].items()}
    R,S,r,mu,b,gap,M,outer_base = (g[key] for key in ("inner_radius","outer_radius",
        "detector_radius","inner_base_mu","inner_added_preload","proper_mass_length_per_real_energy_gap",
        "total_ADM_mass","outer_base_excluding_nominal_work_and_balance"))
    k=cfg["trees_per_batch"]
    q=Q(cfg["probability_one_wrong_frame_per_tree"])
    laws=distributions(k,q,Q(cfg["all_four_error_contamination_for_triple_test"]))

    def middle_mass(pre,n):
        proper=mu+pre+gap*n
        return proper-proper**2/(2*R)

    def tidal(pre,n):
        return 2*middle_mass(pre,n)/r**3

    pressure=[]; balances=[]; transfers=[]
    for pre,i,n in product((Q(0),b),range(2*k+1),range(k+1)):
        middle=float(middle_mass(pre,n))
        inner=shell(0,middle,float(R))
        outer=shell(middle,float(M),float(S))
        initial=shell(float(middle_mass(pre,i)),float(M),float(S))["proper"]
        assert abs(inner["proper"]-float(mu+pre+n*gap)) < 1e-12
        stock=outer["proper"]-float(outer_base+(2*k+i-n)*gap)
        initial_stock=initial-float(outer_base+2*k*gap)
        assert min(stock,initial_stock)>0
        pressure.extend((inner["pressure_over_density"],outer["pressure_over_density"]))
        balances.extend((stock,initial_stock))
        transfers.append(stock-initial_stock)

    def bench(pre,n):
        return tidal(pre,n)-tidal(pre,0)

    span = bench(b,k)-bench(0,k)
    assert span == -2*k*b*gap/(R*r**3)
    increment = bench(0,1)
    quadratic = (bench(0,k)-k*increment)/(k*(k-1))
    assert quadratic == -gap**2/(R*r**3)
    rows={}
    for name,dist in laws.items():
        avg = [sum(p*bench(pr,sum(w)) for w,p in dist.items()) for pr in (0,b)]
        frac=(avg[1]-avg[0])/span
        wrong_pairs=(avg[0]-k*frac*increment)/(quadratic*k*(k-1))
        singles,doubles,triples=bell_tests(dist,k)
        assert (1-frac,1-2*frac+wrong_pairs) == (singles,doubles)
        rows[name]={"excess_tidal_zero_preload":float(avg[0]),"excess_tidal_added_preload":float(avg[1]),
                    "geometric_wrong_fraction":str(frac),"geometric_two_wrong":str(wrong_pairs),
                    "Bell_single_pair_triple":[str(t) for t in (singles,doubles,triples)]}
    assert rows["even_three"]["excess_tidal_zero_preload"]==rows["odd_three"]["excess_tidal_zero_preload"]
    assert rows["even_three"]["Bell_single_pair_triple"]==["3/5","9/25","6/25"]
    assert rows["odd_three"]["Bell_single_pair_triple"]==["3/5","9/25","9/50"]

    # All ensembles below have a random orientation of the wrong labels.
    # A single-preload degeneracy, built from zero/two versus zero/four errors.
    p_two=Q(1,2)
    p_four=p_two*bench(0,2)/bench(0,4)
    assert p_four*bench(0,4)==p_two*bench(0,2)
    assert 4*p_four!=2*p_two
    eps=Q(cfg["illustrative_per_mean_curvature_budget_in_inverse_L0_squared"])
    # Predict two marked geometry sample means by controls n=0,1,K.
    cal_bounds={}
    for name in ("independent","shared"):
        vv=Q(rows[name]["geometric_two_wrong"])
        lin=k*(q-vv)
        weights=(1-lin-vv,lin,vv)
        cal_bounds[name]=float(eps*(1+sum(map(abs,weights))))
    separation=abs(quadratic)*k*(k-1)*q*(1-q)
    assert sum(cal_bounds.values())<float(separation)
    return {"original_birth_branches_verified":checked, "original_heat_gate_dimension":80,
        "degree_test_design_rank":int(np.linalg.matrix_rank([[float(tidal(pr,n)) for n in range(k+1)]
           for pr in (0,b,2*b)]+[[1]*(k+1)])), "rows":rows,
        "single_preload_witness":{"p_two":str(p_two),"p_four":str(p_four),
            "Bell_F_zero_or_two":str(1-2*p_two/k),"Bell_F_zero_or_four":str(1-p_four)},
        "absolute_double_contrast_for_K_in_inverse_L0_squared":float(abs(span)),
        "per_read_budget_example":float(eps),
        "worst_single_F_error_budget_example":float(4*eps/(abs(span)-4*eps)),
        "independent_minus_shared_tidal_at_common_single_F":float(separation),
        "per_law_observation_and_calibration_error_bounds":cal_bounds,
        "shell_checks":{"number_of_static_source_cases":2*(2*k+1)*(k+1),
           "max_static_pressure_over_density":round(max(pressure),12),
           "minimum_available_extra_stock_in_L0":round(min(balances),12),
           "min_max_actual_balance_stock_changes_in_L0":[round(min(transfers),12),round(max(transfers),12)]}}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    payload=json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8")!=payload:
            raise SystemExit("2002 changed")
    else:
        path.write_text(payload,encoding="utf-8")
    print("2002",sha256(payload.encode()).hexdigest()[:12])
