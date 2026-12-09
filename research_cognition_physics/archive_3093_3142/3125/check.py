"""A heavy threshold and an independent reduced-mass spectroscopy window."""
import argparse
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def interpolate(hydrogen, deuterium, x_d, x_hd):
    correction = (deuterium/x_d-hydrogen)/(x_d-1)
    harmonic = hydrogen-correction
    return harmonic, correction, harmonic*x_hd+correction*x_hd**2


def calculate(data):
    lattice = data["BMW"]
    f_ud, f_s = lattice["f_ud"], lattice["f_s"]
    eta = 1-(11-2*4/3)/(11-2*3/3)
    lo = eta*(1-f_ud[0]-f_s[0])
    lo_half_width = eta*(sum(f_ud[1:])+sum(f_s[1:]))
    charm = lattice["direct_f_c"][0]
    d_mass = data["deuteron_proton_mass_ratio"]
    x_d = 1/math.sqrt(d_mass)
    x_hd = math.sqrt((1+1/d_mass)/2)
    measurements = data["Dickenson_2013"]
    h, d, hd = (measurements[k] for k in ("H2", "D2", "HD"))
    a, b, predicted = interpolate(h[0], d[0], x_d, x_hd)
    corners = [interpolate(h[0]+u*h[1], d[0]+v*d[1], x_d, x_hd)[2]
               for u,v in itertools.product((-1,1), repeat=2)]
    sensitivity = -(a+2*b)/(2*(a+b))
    # Perturb the molecular curve without moving all three measured lines
    # or its two lowest Dunham coefficients at x=0.
    derivative_free = (1-x_d)*(1-x_hd)
    amplitude_for_change = .01*(a+2*b)/derivative_free
    assert abs(a+b-h[0]) < 1e-9
    assert abs(a*x_d+b*x_d*x_d-d[0]) < 1e-9
    assert min(corners) > hd[0]+hd[1] or max(corners) < hd[0]-hd[1]
    return {"one_loop_threshold": eta, "LO_prediction_f_c": lo,
            "LO_input_only_outer": [lo-lo_half_width, lo+lo_half_width],
            "direct_f_c": charm, "higher_order_from_light_terms":lattice["higher_order_f_c"][0],
            "two_term_molecular_coefficients_cm_inverse": [a,b],
            "harmonic_only_HD_from_H2": h[0]*x_hd,
            "H2_and_D2_predict_HD":predicted,
            "prediction_input_only_outer": [min(corners),max(corners)],
            "prediction_minus_measured_HD":predicted-hd[0],
            "relative_HD_residual":(predicted-hd[0])/hd[0],
            "model_H2_log_nuclear_to_electron_mass_sensitivity":sensitivity,
            "H2_over_electronic_scale_log_charm_sensitivity_LO":sensitivity*lo,
            "same_qed_projection_with_direct_charm":sensitivity*charm,
            "higher_order_function_amplitude_cm_inverse_for_one_percent_change_of_slope":amplitude_for_change}


def rounded(value):
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value,".10g"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))))
    path=ROOT/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3125 heavy-quark threshold and unfitted molecular isotope verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
