"""Entropy capacity of a fixed-valence Fe shell and of a charge-exchanging one."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path


R = 8.31446261815324
MASS = (12*12.011+14*1.008+2*10.81+55.845+18*14.007)/1000


def binary(p):
    if p in (0,1):
        return 0.
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def run():
    # Five spatial d orbitals, each with two spin states. Count maximal-spin
    # multiplicity at n=6 directly from Slater determinants in M_S=2.
    determinants = list(combinations(range(10),6))
    high_weight = sum(sum(1 if site%2==0 else -1 for site in d)==4 for d in determinants)
    assert len(determinants)==210 and high_weight==5
    delta_s = 48.0   # J/(mol K), independently printed in Seo et al.
    electro = {str(d):R*math.log(d) for d in (2,5,5*high_weight,len(determinants))}
    # Fixed global six electrons per Fe by itself need not fix each local shell.
    fugacity = 1.5
    weights = [math.comb(10,n)*fugacity**(n-6) if n!=6 else 0. for n in range(11)]
    other = sum(weights)
    assert abs(sum(n*w for n,w in enumerate(weights))/other-6)<1.e-12
    all_max = 210+other
    p_peak = other/all_max
    assert abs(math.log(all_max)-10*binary(.6))<1.e-12
    def limit(p):
        return R*(binary(p)+(1-p)*math.log(210)+p*math.log(other))
    def required(s):
        if s<=limit(0): return 0.
        if s>limit(p_peak): return None
        lo,hi=0.,p_peak
        for _ in range(65):
            p=(lo+hi)/2
            if limit(p)<s: lo=p
            else: hi=p
        assert abs(limit(hi)-s)<1.e-11
        return round(hi,9)
    # Independent finite-N count with n_bad unpinned sites, total charge fixed.
    # Empty subgroup n=6 removed. Dynamic programming gives exact multiplicities.
    n_sites, bad = 24, 3
    poly = [1]
    for _ in range(bad):
        new = [0]*(len(poly)+10)
        for j,v in enumerate(poly):
            for n in range(11):
                if n!=6: new[j+n]+=v*math.comb(10,n)
        poly=new
    size = math.comb(n_sites,bad)*210**(n_sites-bad)*poly[6*bad]
    finite_capacity = R*math.log(size)/n_sites
    assert finite_capacity<limit(bad/n_sites)
    cap = electro["210"]
    return {"mass_kg_per_mol":round(MASS,8),"printed_molar_entropy_change":delta_s,
            "central_effective_minimum_dimension_per_Fe":round(math.exp(delta_s/R),6),
            "molar_entropy_caps_J_per_mol_K":{k:round(v,6) for k,v in electro.items()},
            "excess_above_fixed_d6_J_per_mol_K":round(delta_s-cap,7),
            "relative_downward_systematic_to_remove_d6_exclusion":round(1-cap/delta_s,8),
            "fraction_outside_local_d6_lower_bounds_for_entropy_48_47_46_45_44":
                [required(s) for s in (48,47,46,45,44)],
            "total_number_only_thermodynamic_max_molar_entropy":round(R*math.log(all_max),7),
            "geometry_min_slope_K_per_kbar_if_fixed_d6_volumes_23p5_20_17_cm3_per_kg":
                [round(v*1.e2*MASS/cap,7) for v in (23.5,20,17)],
            "partial_27_28_J_per_g_at_333p1K_equivalent_molar_entropy":
                [round(q*1000*MASS/333.1,6) for q in (27,28)],
            "finite_24_sites_exactly_3_bad_molar_cap":round(finite_capacity,7),
            "same_fraction_thermodynamic_cap":round(limit(bad/n_sites),7)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    path=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if json.loads(path.read_bytes())!=result: raise SystemExit("2269 entropy bound differs")
    else: path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2269 fixed shell, global number, conditional valence and phase slope checked")
