"""Radial work-difference test with two nuisance terms and a held-out fifth radius."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def form(x):
    return math.sinh(x)/x if x else 1.0


def differences(values):
    return [a-2*b+c for a,b,c in zip(values,values[1:],values[2:])]


def compute():
    cfg = json.loads((HERE / "radial_inputs.json").read_bytes())
    inner,outer = cfg["shell_radii"]
    radii = cfg["radii"]
    spacing = radii[1]-radii[0]
    assert inner < outer < radii[0] and all(b-a == spacing for a,b in zip(radii,radii[1:]))
    mu = cfg["single_inverse_range"]
    amplitude = cfg["coupling_times_charge"]
    def strength(rate):
        return amplitude*(form(rate*outer)-form(rate*inner))
    def prior_potential(r):
        return cfg["unsubtracted_potential_offset"] + cfg["unsubtracted_massless_monopole"]/r
    def point_reading(r, spectrum):
        return sum(w*strength(rate)*math.exp(-rate*r)/r for rate,w in spectrum)

    nominal = [prior_potential(r)+point_reading(r,[(mu,1)]) for r in radii]
    zs = [r*u for r,u in zip(radii,nominal)]
    d0,d1,d2 = differences(zs)
    assert math.isclose(d1/d0, math.exp(-mu*spacing), rel_tol=1e-10)
    pred2 = d1*d1/d0
    held_out = (pred2 - zs[2] + 2*zs[3]) / radii[4]
    assert abs(held_out-nominal[-1]) < 1e-14

    # Choose two positive residues with exactly the first two radial differences of the single pole.
    low,high = cfg["competing_inverse_ranges"]
    xl,xh,x = (math.exp(-rate*spacing) for rate in (low,high,mu))
    low_share=(x-xh)/(xl-xh)
    assert 0 < low_share < 1
    spectrum=[]
    for rate,share in ((low,low_share),(high,1-low_share)):
        denominator = strength(rate)*math.exp(-rate*radii[0])*(1-math.exp(-rate*spacing))**2
        spectrum.append([rate,share*d0/denominator])
    competitor_raw=[r*point_reading(r,spectrum) for r in radii]
    # Zero of the potential and a possible stray 1/r term are unconstrained in this test.
    first_offset,second_offset = [z-v for z,v in zip(zs[:2],competitor_raw[:2])]
    slope = (second_offset-first_offset)/spacing
    intercept = first_offset-radii[0]*slope
    competitor=[(v+intercept)/r+slope for r,v in zip(radii,competitor_raw)]
    assert max(abs(a-b) for a,b in zip(competitor[:4],nominal[:4])) < 1e-14
    ds=differences([r*u for r,u in zip(radii,competitor)])
    excess=d0*(xl-x)*(x-xh)
    assert math.isclose(ds[2]-pred2, excess, rel_tol=3e-9)
    assert math.isclose(competitor[4]-held_out,excess/radii[4],rel_tol=4e-9)

    sigma=cfg["potential_absolute_error"]
    e0,e1,_=[(a+2*b+c)*sigma for a,b,c in zip(radii,radii[1:],radii[2:])]
    assert d0>e0 and d1>e1
    remainder=(radii[2]+2*radii[3])*sigma
    lower=((d1-e1)**2/(d0+e0)-zs[2]+2*zs[3]-remainder)/radii[4]
    upper=((d1+e1)**2/(d0-e0)-zs[2]+2*zs[3]+remainder)/radii[4]
    assert lower < nominal[4] < upper < competitor[4]-sigma
    return {"single_pole_potential_readings":nominal,"positive_mixture_readings":competitor,
            "mixture_inverse_ranges_and_positive_relative_residues":spectrum,
            "radial_differences_single_pole":[d0,d1,d2],"radial_differences_mixture":ds,
            "inferred_inverse_range":-math.log(d1/d0)/spacing, "unseen_fifth_prediction":held_out,
            "nonnegative_spectrum_fifth_lower_at_nominal_inputs":held_out,
            "fifth_difference_competitor_minus_single":competitor[4]-held_out,
            "conservative_fifth_prediction_with_input_errors":[lower,upper],
            "sensitivity_gap_after_all_errors":competitor[4]-sigma-upper,
            "same_operator_positive_spectrum_variance":(xl-x)*(x-xh)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=compute()
    path=HERE/"radial_results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==result
        print("3295 offset-free radial holdout and spectral positivity verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
