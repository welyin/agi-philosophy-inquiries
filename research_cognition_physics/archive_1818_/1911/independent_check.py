"""Finite open slab readout of a spatial response in the presence of boundary data."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def annihilator(c):
    # Coefficients for S0, S1=(B1+B-1)/2, S2=(B2+B-2)/2.
    return [(1+2*c)/(4*(1+c)), -F(1,2), 1/(4*(1+c))]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    length = cfg["longitudinal_stretch"]
    harmonic_numbers = cfg["lattice_settings"]
    assert length == 96 and harmonic_numbers == [1,3,5,7]
    z = [n*n for n in harmonic_numbers]
    # Multiplication by the common denominator reduces both claims to polynomial
    # identities of degree <=4. Distinct exact-rational check points suffice.
    for x in map(F,(0,1,2,3,6,19)):
        response = [u/(u+x)+F(3,10)*u-F(1,17)*u**2 for u in z]
        a = dot(response[:3],[F(150,128),-F(25,128),F(3,128)])
        d = dot(response,[-5,9,-5,1])
        assert a == 225/((1+x)*(9+x)*(25+x))
        assert d/a == F(1024,5)*x/(49+x)
    # The common five-station analysis accepts either/both an arbitrary affine
    # background and a homogeneous Yukawa solution of the tested single mass.
    for c in (F(1), F(6,5), F(13,8), F(7), F(99)):
        weights = annihilator(c)
        assert sum(abs(w) for w in weights) == 1
        assert dot(weights,[1,-1,1]) == 1
        assert dot(weights,[1,1,1]) == dot(weights,[1,c,2*c*c-1]) == 0
    signal = F(5,4)
    c = F(13,8)
    station_example = [signal*(-1)**j+F(1,3)+F(1,8)*v for j,v in
                       enumerate([1,c,2*c*c-1])]
    assert dot(annihilator(c),station_example) == signal
    limit = (station_example[0]-station_example[1])/2
    bounds = sorted([limit,limit+(station_example[2]-station_example[0])/8])
    assert bounds[0] < signal < bounds[1]
    band = json.loads((HERE.parent/"1910/inputs.json").read_bytes())["maximum_longitudinal_probe_half_band"]
    margin = band-max(harmonic_numbers)/length
    rows = []
    for periods in [8,32]:
        # psi ~ cos^2(pi*x/(2*h)), |x|<=h. Fourier tail above the spare band.
        h = periods*math.pi*length
        b = margin*h/math.pi
        tail = 4/(15*math.pi**2*b**5*(1-1/b**2)**2)
        assert b > 1 and margin < 1/length
        for n in harmonic_numbers:
            assert 4*periods*n > 2  # the w=cos^4 envelope has harmonics 0,1,2
        rows.append({"aperture_half_length_over_piL":periods,
                     "necessary_uniform_half_slab_over_piL":periods+1,
                     "prob_outside_spare_band_upper":float(f"{tail:.10g}"),
                     "smear_error_over_max_abs_contrast_upper":float(f"{2*math.sqrt(tail):.10g}")})
    # A source-free harmonic Einstein perturbation f=cos(qx)cosh(qy)
    # is indistinguishable on y=0 under all five translated x samplers.
    q = 2*7/length
    y2 = 1/q
    assert abs(q*q*math.cosh(q*y2)-q*q*math.cosh(1)) < 1e-15
    x = F(1,3)
    a = F(225,1)/math.prod(u+x for u in z[:3])
    return {
        "finite_boundary_example":{"symmetric_readings":[str(v) for v in station_example],
            "cosh_mu_a":str(c),"recovered_apertured_coefficient":str(signal),
            "unknown_mass_allowed_extrema":[str(v) for v in bounds],
            "worst_line_coefficient_error_per_uniform_station_error":1},
        "example_mu_squared_over_z1":str(x),"residue_estimate_over_A":str(a),
        "residual_over_estimated_residue":str(F(1024,5)*x/(49+x)),
        "length":length,"longitudinal_spare_band_lowest":round(margin,11),
        "physical_center_spacing_over_piL":"1/2","phase_locked_target_gain":"1/2",
        "finite_apertures":rows, "sheet_counterexample_second_y_over_inverse_q":1,
        "sheet_counterexample_response_y2_over_y0":round(math.cosh(1),10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    output = run()
    body = json.dumps(output,ensure_ascii=False,indent=2)+"\n"
    path = HERE/"independent_results.json"
    if args.check:
        if output != json.loads(path.read_bytes()):
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body,encoding="utf8")
    print(hashlib.sha256(body.encode()).hexdigest()[:12], "open slab, transverse holdout and contact cancellation")
