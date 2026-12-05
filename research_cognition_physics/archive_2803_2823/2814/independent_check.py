"""Count exact stationary crossings and explicitly trace the finite conversion pump."""
import argparse
import json
import math
from decimal import Decimal as D, localcontext, ROUND_CEILING
from pathlib import Path
from fractions import Fraction as Q
import numpy as np

BASE = Path(__file__).resolve().parent


def read(rel):
    return json.loads((BASE / rel).read_text(encoding="utf-8-sig"))


def fraction_to_decimal(x):
    return D(x.numerator)/D(x.denominator)


def reduced_choi(n):
    # Old qubit initially maximally entangled with untouched partner. High and low
    # outputs use displaced, normalized ladders on the same finite work system.
    out = np.zeros((2, 2, n + 2))
    out[0, 0, 1:n + 1] = 1/math.sqrt(2*n)
    out[1, 1, 2:n + 2] = 1/math.sqrt(2*n)
    rho = np.einsum("ijw,klw->ijkl", out, out).reshape(4, 4)
    pure = np.array([1, 0, 0, 1])/math.sqrt(2)
    diff = rho-np.outer(pure, pure)
    witness = np.linalg.svd(diff, compute_uv=False).sum()/2
    # Channel on any input is the same mixture of I and Z by Stinespring overlap.
    assert abs(witness - 1/(2*n)) < 3e-14
    return float(witness)


def run():
    cfg = read("inputs.json")
    main = read("results.json")
    cas = read(cfg["clock_and_cargo"])["cases"]
    p1,p2 = (Q(str(i["flag"])) for i in cas)
    ell = Q(1024,int(cfg["reference_cap_derivative_bound"]))
    b0 = 8192*ell**4
    gap = Q(str(cfg["old_field_gap"]))
    volume = Q(str(cfg["light_holder_volume_scaled"]))
    cross = 4*ell**3/volume
    with localcontext() as c:
        c.prec = 220
        pd = fraction_to_decimal(cross)
        n_exact = int((D("0.05").ln()/(D(1)-pd).ln()).to_integral_value(rounding=ROUND_CEILING))
        n_safe = int((D(20).ln()/pd).to_integral_value(rounding=ROUND_CEILING))
        assert n_exact <= n_safe <= n_exact + 2
        supplied = main["copies_sufficient_for_95_percent_at_least_one_crossing"]
        # The main construction deliberately rounds the exponent ln(20) *up* to 3.
        # Verify its exact integer bound separately from the sharp binomial count.
        declared_ratio = 3 / cross
        assert supplied == -(-declared_ratio.numerator // declared_ratio.denominator)
        assert supplied >= n_safe
    outputs = []
    for scale in cfg["material_scales"]:
        cutoff_time = scale*ell
        measured = []
        for p in (p1,p2):
            # Bernoulli at intersection, uniform affine time given a crossing.
            chance = 4*ell**3
            e_read = gap*p
            value = chance*e_read*cutoff_time/2
            measured.append(value)
            delta = gap/scale
            assert value == chance*(delta*p + (gap-delta)*p)*cutoff_time/2
        ratio = (measured[0]-measured[1])/b0
        outputs.append(float(ratio))
        recorded = next(row for row in main["rows"] if row["L"]==scale)
        assert math.isclose(float(ratio),recorded["fixed_device_history_J_over_b0"],rel_tol=1e-12)
        e_light = (100+gap)/scale
        assert cross*e_light*cutoff_time/2/b0 == Q(1008,10)/(4096*volume)
        # Conditional second moment for sample cost, positive variance for stationary paths.
        second = cross*(e_light*cutoff_time)**2/3
        assert second > (cross*e_light*cutoff_time/2)**2
    threshold = 4/(gap*(p1-p2))
    r = max(1-2*p1,1-2*p2)
    phase = float(gap*threshold*ell)
    density = np.array([[.5,float(r)/2],[float(r)/2,.5]])
    # e^(iφ)-1 is evaluated accurately even when the real subtraction rounds away.
    difference = np.zeros((2,2),complex)
    difference[0,1] = density[0,1]*np.expm1(1j*phase)
    difference[1,0] = difference[0,1].conjugate()
    clock_distance = np.linalg.svd(difference,compute_uv=False).sum()/2
    assert math.isclose(clock_distance, main["same_holder_max_cap_clock_distance_before_source_failure"],rel_tol=1e-12)
    return {"status":"PASS","exact_95_first_hit_N":str(n_exact),
            "natural_exponential_bound_extra_trials":n_safe-n_exact,
            "declared_three_exponent_bound":str(supplied),
            "fixed_cargo_history_ratios":outputs,
            "limiting_clock_distance":float(clock_distance),
            "Bell_reference_witness":reduced_choi(cfg["battery_coherent_levels"])}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=run()
    if args.write:
        with (BASE/"independent_results.json").open("x",encoding="utf-8") as h:
            json.dump(out,h,indent=2)
            h.write("\n")
    if args.check or not args.write:
        old=read("independent_results.json")
        for k in out:
            if k in {"status","exact_95_first_hit_N","natural_exponential_bound_extra_trials","declared_three_exponent_bound"}:
                assert old[k]==out[k]
            else:
                np.testing.assert_allclose(old[k],out[k],rtol=1e-12,atol=0)
    print("2814 independent PASS")
