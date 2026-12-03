"""Audit the two Si thermomechanical comparisons using printed numbers only."""
import argparse
import hashlib
import json
from decimal import Decimal as D
from itertools import combinations, product
from pathlib import Path


HERE = Path(__file__).resolve().parent
ONE = D(1)
PPB = D("1e-9")
# Bartl et al. (2009), table 2. Temperatures in deg C, relative spacings in ppb.
RUNS = [tuple(map(D, row)) for row in [
    ("21.131", ".026", "1954.0", "4.9"),
    ("24.205", ".118", "1943.6", "5.6"),
    ("21.147", ".002", "1955.7", "4.4")]]
# Coefficients a0,a1 in 1e-9 / K and 1e-9 / K^2, respectively: Eqs. (5), (7).
CENTERS = list(map(D, ["2553.0","4.32","2555.4","4.58"]))
WIDTHS = list(map(D, ["1.2",".37",".2",".04"]))


def expansion_ratio(temp, params):
    a,b,c,d = (x*PPB for x in params)
    x = temp-20
    return (1+x*(a+b*x))/(1+x*(c+d*x))


def extrema(row, params):
    """Evaluate the rational law at both endpoints and interior stationary points."""
    temp,err = row[:2]
    a,b,c,d = (x*PPB for x in params)
    locs = [temp-err,temp+err]
    # Derivative numerator at x=temp-20 is A*x^2+B*x+C.
    A,B,C = b*c-a*d,2*(b-d),a-c
    roots = []
    if A and B*B>=4*A*C:
        rad = (B*B-4*A*C).sqrt()
        q = -(B + (rad if B>=0 else -rad))/2
        roots = [q/A,C/q] if q else [D(0)]
    elif not A and B:
        roots = [-C/B]
    locs.extend(20+x for x in roots if temp-err<20+x<temp+err)
    vals = [expansion_ratio(t,params) for t in locs]
    return min(vals),max(vals)


def hot_prediction_box():
    # At these positive x the derivatives of ln(1+a*x+b*x^2) with respect to
    # a and b increase with x. The hot/cold ratio is therefore monotone in
    # each coefficient separately, even when the temperatures vary.
    t0,th = RUNS[:2]
    candidates = []
    for signs in product((-1,1),repeat=4):
        params = [a+s*b for a,b,s in zip(CENTERS,WIDTHS,signs)]
        hot_low,hot_high = extrema(th,params)
        cold_low,cold_high = extrema(t0,params)
        candidates += [((1+(t0[2]-t0[3])*PPB)*hot_low/cold_high-1)/PPB,
                       ((1+(t0[2]+t0[3])*PPB)*hot_high/cold_low-1)/PPB]
    return min(candidates),max(candidates)


def rounded(x, places=7):
    return float(round(x,places))


def run():
    t0,_,v0,_ = RUNS[0]
    predictions = [((1+v0*PPB)*expansion_ratio(t,CENTERS)/
                    expansion_ratio(t0,CENTERS)-1)/PPB for t,_,_,_ in RUNS]
    halfwidth = max(abs(a[2]-b[2])/(a[3]+b[3]) for a,b in combinations(RUNS,2))
    low = max(row[2]-halfwidth*row[3] for row in RUNS)
    high = min(row[2]+halfwidth*row[3] for row in RUNS)
    assert low == high and halfwidth == D("1.21")
    a,b,db,span = map(D,[".948",".036",".009","22.8"])
    delta_left,delta_right = (a*span + sign*b*span**2/2 for sign in (1,-1))
    contrast = delta_left-delta_right
    sign_margin = (b-2*db)*span**2
    assert contrast == D("18.71424") and delta_left+delta_right==D("43.2288")
    # A constant strain matches total elongation exactly but misses both halves.
    assert D(2)*a*span==delta_left+delta_right and delta_left!=delta_right
    # Positive preparations have identical deposited energy and stress moment.
    gammas = (1,2,3)
    energies = [(1,0,1),(0,2,0)]
    counts = [(sum(u),sum(g*v for g,v in zip(gammas,u))) for u in energies]
    assert counts==[(2,4),(2,4)]
    return dict(
        bartl_2009=dict(
            normalization_run=1,macro_to_lattice_prediction_ppb=[rounded(v) for v in predictions],
            measured_minus_prediction_ppb=[rounded(r[2]-v) for r,v in zip(RUNS,predictions)],
            constant_lattice_ratio_minimum_marginal_widths=rounded(halfwidth),
            constant_at_minimum_ppb=rounded(low),
            hot_run_prediction_box_printed_coefficient_and_temperature_widths_ppb=[
                rounded(x) for x in hot_prediction_box()]),
        massa_2015_conditional_new_endpoint_test=dict(
            span_mm=rounded(2*span),predicted_left_and_right_extension_pm=[
                rounded(delta_left),rounded(delta_right)],
            total_pm=rounded(delta_left+delta_right),contrast_pm=rounded(contrast),
            contrast_slope_marginal_width_pm=rounded(db*span**2),
            two_slope_width_lower_pm=rounded(sign_margin),
            max_error_per_fiducial_displacement_for_sign_pm=rounded(sign_margin/4)),
        fixed_energy_and_strain_counterexample=dict(
            mode_response_weights=gammas,internal_energies=energies,
            total_and_stress_moment=counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    outfile = HERE/"independent_results.json"
    data = (json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if data!=outfile.read_bytes():
            raise SystemExit("silicon measurements or conditional bounds changed")
    else:
        outfile.write_bytes(data)
    print("2100 independent silicon comparison",hashlib.sha256(data).hexdigest()[:12])

