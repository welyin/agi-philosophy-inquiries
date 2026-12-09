"""Twisted matter cubic couplings in the factorized standard-embedding Z3 orbifold."""

import argparse
import itertools
import json
import math
from pathlib import Path


def selection():
    points = list(itertools.product(range(3), repeat=3))
    multiplicities = [0]*4
    unordered = set()
    rank_support = {}
    for a,b,c in itertools.product(points, repeat=3):
        if any((i+j+k) % 3 for i,j,k in zip(a,b,c)):
            continue
        multiplicities[sum(i != j for i,j in zip(a,b))] += 1
        unordered.add(tuple(sorted((a,b,c))))
        if a == (0,0,0):
            rank_support[b] = c
    assert len(rank_support) == len(set(rank_support.values())) == 27
    return {"total_ordered":len(points)**3,"ordered_by_number_of_split_planes":multiplicities,
            "forbidden_ordered":len(points)**3-sum(multiplicities),
            "unordered_allowed":len(unordered),"fixed_first_permutation_rank":len(rank_support)}


def gaussian(a, split, cut):
    u, v = (2/3,1/3) if split else (0.,0.)
    return math.fsum(math.exp(-a*((i+u)**2-(i+u)*(j+v)+(j+v)**2))
                     for i,j in itertools.product(range(-cut,cut+1), repeat=2))


def tail(a, cut):
    start = cut+1-2/3
    return 4*(1+math.sqrt(2*math.pi/a))*math.exp(-a*start**2/2)/(
        1-math.exp(-a*(start+0.5)))


def couplings(areas):
    cut = 8
    ratios = [gaussian(a,True,cut)/gaussian(a,False,cut) for a in areas]
    result = {}
    for bits in itertools.product((0,1),repeat=3):
        normalization = math.prod(gaussian(a,False,cut) for a in areas)
        value = math.prod(gaussian(a,s,cut) for a,s in zip(areas,bits))/normalization
        prediction = math.prod(r for r,s in zip(ratios,bits) if s)
        assert abs(prediction-value) < 2e-14
        result["".join(map(str,bits))] = round(value,12)
    return {"action_coefficients":areas, "volume_factor":math.prod(areas),
            "twisted_Y_over_same_fixed_point":result,
            "max_tail_per_plane_sum":float(f"{max(tail(a,cut) for a in areas):.3g}")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = {"round":3160,"support":selection(),
               "one_loop_beta_E6_SU3_E8":[-3*12+36*3,
                                          int(-3*3+(3*27+81)/2),-3*30],
               "equal_volume_backgrounds":[couplings([6,9,12]),couplings([8,6.75,12])]}
    path = Path(__file__).with_name("independent_results.json")
    rendered = json.dumps(payload,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        if path.read_text(encoding="utf-8") != rendered:
            raise SystemExit("3160 independent output differs")
        print("3160 independent check passed")
    else:
        path.write_text(rendered,encoding="utf-8")


if __name__ == "__main__":
    main()
