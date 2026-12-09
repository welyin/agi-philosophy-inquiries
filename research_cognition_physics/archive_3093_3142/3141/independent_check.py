"""Two physical perturbations of three E8 mass gaps; predict the unused third line."""
import argparse
import json
import math
from pathlib import Path


def compute():
    ratios = [1.,2*math.cos(math.pi/5),2*math.cos(math.pi/30)]
    ff = [17.8933,24.9467,53.6799]
    slopes = [f/(ff[0]*r) for f,r in zip(ff,ratios)]
    log_slopes = [s/r for s,r in zip(slopes,ratios)]
    mixing = (log_slopes[2]-1)/(log_slopes[1]-1)
    # Linear consistency for an arbitrary mixture of the two source directions.
    for radial, thermal in [(1.,0.),(0.,1.),(.8,.25),(-.4,.3)]:
        d = [radial+z*thermal for z in log_slopes]
        assert abs(d[2]-((1-mixing)*d[0]+mixing*d[1])) < 1e-13
    # Independent transfer-matrix results (both published as squared shifts).
    numeric_f2, err_f2 = 1.393,.017
    numeric_f3, err_f3 = 3.16,.30
    f2_to_abs = numeric_f2/ratios[1]
    predicted_f3 = ratios[2]**2*(1-mixing+mixing*numeric_f2/ratios[1]**2)
    predicted_error = ratios[2]**2*mixing*err_f2/ratios[1]**2
    m1 = 1.2
    delta = .01*m1
    return {"mass_ratios":ratios,"thermal_form_factors_same_scale":ff,
            "thermal_dm_over_dm1":slopes,"thermal_dlogm_over_dlogm1":log_slopes,
            "mixed_dlog3_coefficient_for_dlog2":mixing,
            "transfer_matrix":{"m2_squared_slopes":[numeric_f2,err_f2],
                "m3_squared_slopes":[numeric_f3,err_f3],
                "absolute_m2_slope_from_lattice":f2_to_abs,
                "predicted_squared_m3_slope_from_lattice_m2":[predicted_f3,predicted_error],
                "direct_FF_squared_slopes":[f/ff[0] for f in ff]},
            "experiment":{"NMR_field_T":[4.7,.3],"neutron_field_T":4.7,
                "temperature_K":.4,"scale_m1_meV":m1,"quoted_nominal_resolution_meV":.1,
                "masses_from_one_gap_meV":[m1*r for r in ratios],
                "spacing_between_m3_and_two_m1_meV":m1*(2-ratios[2]),
                "one_percent_m1_shift_directional_separation_m2_meV":delta*(ratios[1]-slopes[1]),
                "one_percent_m1_shift_directional_separation_m3_meV":delta*(ratios[2]-slopes[2])},
            "sources":["https://arxiv.org/pdf/2005.13302","https://arxiv.org/pdf/hep-th/0507133",
                       "https://arxiv.org/pdf/hep-th/0208016"]}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return round(value,9) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = rounded(compute())
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if data != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3141 independent mismatch")
        print("3141 independent OK")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
