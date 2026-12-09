"""Measured elastic tensor, two boundary protocols, and gravity sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def calculate(data):
    elastic = data["Ogi_2006_table_I_mean"]
    gravity = data["Heyl_1924_quartz"]
    design = data["design"]
    c11, c12, c13, c14, c33, c44 = (elastic[k] * 1e9 for k in
        ("C11_GPa", "C12_GPa", "C13_GPa", "C14_GPa", "C33_GPa", "C44_GPa"))
    c66 = (c11-c12)/2
    stiff = np.array([[c11,c12,c13,c14,0,0], [c12,c11,c13,-c14,0,0],
                      [c13,c13,c33,0,0,0], [c14,-c14,0,c44,0,0],
                      [0,0,0,0,c44,c14], [0,0,0,0,c14,c66]])
    assert np.linalg.eigvalsh(stiff)[0] > 0
    soft = np.linalg.inv(stiff)
    density = elastic["density_kg_m3"]
    mass = gravity["mass_kg"]
    vol = mass/density
    light = design["c_m_s"]
    g = design["illustrative_g_m_s2"]
    best = gravity["best_precision_fraction"]
    average = gravity["mean_precision_fraction"]
    on_modulus = (c33-c11)/c11
    natural_fraction = (c33-c11)/(density*light**2)
    eps = design["fixed_uniaxial_strain"]
    stress = design["fixed_uniaxial_stress_Pa"]
    u1 = [0.5*vol*stiff[j,j]*eps**2 for j in (0,2)]
    u2 = [0.5*vol*soft[j,j]*stress**2 for j in (0,2)]
    trials = {}
    for name, work in [("all_other_strains_zero",u1), ("all_other_tractions_zero",u2)]:
        delta = work[1]-work[0]
        trials[name] = {"work_basal_J": work[0], "work_axis_J": work[1], "delta_work_J": delta,
                        "unit_transfer_delta_mass_kg": delta/light**2,
                        "unit_transfer_delta_force_N": g*delta/light**2,
                        "unit_transfer_delta_fraction": delta/(mass*light**2),
                        "best_old_sensitivity_over_signal": best*mass*light**2/abs(delta)}
    assert trials["all_other_strains_zero"]["delta_work_J"] > 0
    assert trials["all_other_tractions_zero"]["delta_work_J"] < 0
    return {"volume_m3_inferred": vol, "stiffness_contrast_vs_basal": on_modulus,
            "modulus_weighting_example_predicted_fraction": design["example_unstrained_modulus_fraction_weighting"]*on_modulus,
            "best_and_mean_resolution_on_modulus_weighting": [best/on_modulus,average/on_modulus],
            "stiffness_energy_density_scale_fraction": natural_fraction,
            "best_and_mean_resolution_on_energy_density_weighting":
                [best/natural_fraction,average/natural_fraction],
            "best_and_mean_old_mass_resolutions_microgram": [mass*best*1e9,mass*average*1e9],
            "compliances_TPa_inverse_basal_axis": [soft[j,j]*1e12 for j in (0,2)],
            "paid_strain_work_counterfactual": trials}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(x) for x in obj]
    return float(format(obj,".10g")) if isinstance(obj,float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))))
    path = ROOT/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3118 quartz rotation, elastic protocols and gravitational readouts verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
