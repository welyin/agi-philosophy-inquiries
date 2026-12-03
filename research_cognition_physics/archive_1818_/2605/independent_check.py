"""Integer inverse problem and an exact full-counting-statistics cross-check."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")


def moment(mult, order):
    return sum(n*q**order for q,n in enumerate(mult, 1))


def enumerate_spectra(heat, electric):
    """No external charge cutoff. The electric response bounds the support."""
    max_charge = 1
    while (max_charge+1)**3 <= electric:
        max_charge += 1
    counts = [0]*max_charge
    solutions = []

    def visit(q, h, g):
        if q == 1:
            if h == g:
                counts[0] = h
                result = tuple(counts)
                assert moment(result,1) == heat and moment(result,3) == electric
                solutions.append(result)
            return
        for n in range(min(h//q, g//(q**3))+1):
            counts[q-1] = n
            visit(q-1, h-q*n, g-q**3*n)

    visit(max_charge, heat, electric)
    return solutions


def exact_counting(mult):
    # One elementary bias cell per unit |charge|, for each of |charge| chiral modes.
    weights = [1]
    trials = 0
    for q,m in enumerate(mult,1):
        for _ in range(m*q*q):
            enlarged = weights + [0]*q
            for charge,count in enumerate(weights):
                enlarged[charge+q] += count
            weights = enlarged
            trials += 1
    denominator = 1 << trials
    assert sum(weights) == denominator
    mean = Fraction(sum(i*n for i,n in enumerate(weights)), denominator)
    second = sum((i-mean)**2*n for i,n in enumerate(weights))/denominator
    fourth = sum((i-mean)**4*n for i,n in enumerate(weights))/denominator - 3*second**2
    assert 2*mean == moment(mult,3)
    assert 4*second == moment(mult,4)
    assert -8*fourth == moment(mult,6)
    return {"elementary_independent_trials":trials, "mean":str(mean),
            "variance":str(second),"fourth_cumulant":str(fourth),
            "normalized_sixth_charge_moment":moment(mult,6)}


def run():
    sizes = []
    for scale in range(1,5):
        options = enumerate_spectra(18*scale,246*scale)
        targets = (930*scale,1350*scale)
        matching = {str(target):[list(spec) for spec in options if moment(spec,4)==target]
                    for target in targets}
        sizes.append({"scale":scale,"count_given_first_and_third":len(options),
                      "given_fourth_as_well":matching})
    one = enumerate_spectra(18,246)
    ordered = sorted(one,key=lambda spec:moment(spec,4))
    noise = [moment(s,4) for s in ordered]
    assert noise == [930,1046,1350]
    differences = sorted({a-b for a in noise for b in noise})
    assert differences[-1] == 420 and differences[-2] == 304
    assert [r["count_given_first_and_third"] for r in sizes] == [3,34,172,594]
    assert all(len(sizes[k]["given_fourth_as_well"][str(1350*(k+1))])==1 for k in range(3))
    alternatives = sizes[3]["given_fourth_as_well"]["5400"]
    assert len(alternatives)==2
    for q in range(1,100):
        value = 7*q**4-37*q**3+144*q
        assert value==q*(q-3)*(q-4)*(7*q+12) and value>=0
    return {"one_scale_all_absolute_charge_spectra": [
               {"multiplicities_q1_up":list(s),"noise":moment(s,4),
                "fermion_components":sum(s),"counting":exact_counting(s)} for s in ordered],
           "allowed_signed_noise_differences":differences,
           "worst_joint_rounding_half_gaps":{"heat":.5,"electric_given_heat":3,
               "noise_or_difference":58},
           "multiples_with_no_assumed_repeat":sizes,
           "fourfold_counterexamples_counting":[exact_counting(s) for s in alternatives]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(run(), indent=2)+"\n").encode("utf-8")
    if args.check:
        if OUT.read_bytes()!=encoded:
            raise SystemExit("independent results differ")
    else:
        OUT.write_bytes(encoded)
    print("PASS "+hashlib.sha256(encoded).hexdigest()[:12])
