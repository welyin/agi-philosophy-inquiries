import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
ELECTRON_CHARGE = 1.602176634e-19
KB = 1.380649e-23

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def run(d):
    baseline = read(HERE/d["oscillator"])
    sheet = read(HERE/d["charged_sheet_result"])
    turns = d["slope_turns_per_m"]
    impulse_per_e = H*turns
    # Complete 4 sign/sweep arms at each of two transverse twist biases.
    t = d["stroke_s"]
    gamma = 2*math.pi*baseline["mechanical_frequency_Hz"]/baseline["mechanical_Q"]
    variance = 2*baseline["mechanical_mass_kg"]*KB*baseline["temperature_K"]*gamma*t
    sigma = math.sqrt(variance)
    loads = {y:r["64"] for y,r in sheet["fixed_seam_transverse_pump_e"].items()}
    contrast = loads["0.5"]-loads["0"]
    z = d["readout_sigma_multiple"]
    n_arm = math.ceil((z*sigma/(impulse_per_e*contrast))**2/2)
    illustrative_discrete_extra = impulse_per_e*d["untracked_curvature_impulse_unit_e_at_pi"]
    finite = read(HERE/d["finite_time_data"])["signed_finite_time"]
    finite_contrast = {}
    for temperature in ("0.001", "0.55"):
        tag = "140ns_" + temperature + "K"
        difference = finite["y=pi_"+tag]["charge_odd_e"] - finite["y=0_"+tag]["charge_odd_e"]
        finite_contrast[temperature] = impulse_per_e * difference
    return dict(
        finite_time_140ns_impulse_contrast_by_K=finite_contrast,
        proposed_flux_gradient_Wb_per_m=turns*H/ELECTRON_CHARGE,
        impulse_per_forward_electron_kg_m_s=impulse_per_e,
        adiabatic_impulse_by_y_turns={k:impulse_per_e*v for k,v in loads.items()},
        impulse_contrast_kg_m_s=impulse_per_e*contrast,
        rms_single_clamped_force_integral_kg_m_s=sigma,
        conditional_gaussian_repetitions_per_arm=n_arm,
        conditional_gaussian_total_completions=8*n_arm,
        min_three_sigma_contrast_in_e_for_registered_total=
            z*sigma/(impulse_per_e*math.sqrt(2*d["example_total_completed_moves"]/8)),
        neutral_rotor_extra_contrast_kg_m_s=illustrative_discrete_extra)

def stable(d):
    if isinstance(d,dict):return {k:stable(v) for k,v in d.items()}
    if isinstance(d,float):return float(format(d,'.10g'))
    return d

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    cfg=ap.parse_args()
    out=stable(run(read(HERE/"force_inputs.json")))
    target=HERE/"force_results.json"
    if cfg.check:
        assert out==read(target)
        print("3784 flux-gradient force, noise exposure and hidden rotor calibrations verified")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
