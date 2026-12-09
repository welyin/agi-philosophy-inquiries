"""Independent two-body RF scale, four-body predictions, and measured cloud dynamics."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def scale_factors(angular, residual_sq, time, steps):
    """Castin–Dum equations. Positive residual_sq accelerates outward."""
    dt = time/steps
    state = np.r_[np.ones(3), np.zeros(3)]
    def deriv(y):
        b = y[:3]
        accel = angular**2/(b*np.prod(b)) + residual_sq*b
        return np.r_[y[3:], accel]
    for _ in range(steps):
        k1 = deriv(state)
        k2 = deriv(state + dt*k1/2)
        k3 = deriv(state + dt*k2/2)
        k4 = deriv(state + dt*k3)
        state += dt*(k1+2*k2+2*k3+k4)/6
    return state[:3]


def run(cfg):
    c, two, near, few, cloud = (cfg[key] for key in
        ["constants", "two_body_map_2005_channel12", "near_pole_map_2013_for_sensitivity_only",
         "few_body", "pure_cloud"])
    def atom_nm(field):
        det = field-two["pole_G"]
        return c["a0_nm"]*two["background_a0"]*(1+two["width_plus_G"]/det)*(1+two["background_slope_per_G"]*det)
    m = c["Li6_mass_u"]*c["u_kg"]
    hbar = c["h_Js"]/(2*math.pi)
    rf = cfg["rf_2013_direct"]
    rf_halo_nm = 1e9*hbar/math.sqrt(m*c["h_Js"]*rf["binding_kHz"]*1e3)
    field = cloud["field_G"]
    a = atom_nm(field)
    dd = a*few["a_dd_over_a"]
    near_nm = c["a0_nm"]*near["background_a0"]*(1-near["width_minus_G"]/(field-near["pole_G"]))
    omega = 2*math.pi*np.array(cloud["trap_Hz_nominal"])
    bar = np.prod(omega)**(1/3)
    numero = (c["kB_J_K"]*cloud["ideal_Tc_uK"]*1e-6/(hbar*bar))**3/cloud["Tc_N_factor"]
    aho = math.sqrt(hbar/(2*m*bar))
    r0_um = 1e6*aho*bar/omega*(15*numero*dd*1e-9/aho)**0.2
    anti = (2*math.pi*cloud["x_anti_Hz_at_800G"])**2
    models = {"no_residual": [0,0,0], "x_anti_only": [1,0,0],
              "x_anti_equal_transverse_focusing": [1,-.5,-.5]}
    sizes = {}
    for name, signs in models.items():
        args = (omega, anti*np.array(signs), 1e-3*cloud["time_ms"])
        coarse, fine = [scale_factors(*args, steps) for steps in (960,1920)]
        assert max(abs(coarse-fine)) < 2e-7
        radii = r0_um*fine
        sizes[name] = {"x_y_um": radii[:2].tolist(), "aspect_y_over_x": radii[1]/radii[0]}
    loss = cfg["loss_715_and_770_in_1e_minus13_cm3_per_s"]
    low = loss["715"]
    high = loss["770"]
    length_ratio = a/atom_nm(715)
    pred_ratio = length_ratio**(-few["dd_loss_exponent"])
    gas = cloud["quoted_density_cm_minus3"]*(dd*1e-7)**3
    mixture=cfg["mixture_2008"]
    return {
        "rf_at_781G": {"zero_range_inverted_length_nm": rf_halo_nm,
                       "frequency_only_linear_error_nm": 0.5*rf_halo_nm*rf["error_kHz"]/rf["binding_kHz"],
                       "independent_2005_length_nm": atom_nm(rf["field_G"])},
        "a_715_and_770_nm": [atom_nm(715),a],
        "a_dd_at_770_nm": dd, "2013_local_pole_only_at_770_nm": near_nm,
        "born_dd_at_770_nm": few["born_dd_over_a"]*a,
        "TF_radius_Born_to_four_body_ratio": (few["born_dd_over_a"]/few["a_dd_over_a"])**0.2,
        "molecule_count_from_reported_ideal_Tc": numero, "initial_TF_radii_um": r0_um.tolist(),
        "expansion_1p2ms": sizes,
        "density_scale": {"quoted_density_gas_parameter_using_new_dd": gas,
            "LHY_over_MF_chemical_potential_diagnostic": 32*math.sqrt(gas/math.pi)/3},
        "loss_microscopic_length_ratio": length_ratio, "elastic_cross_section_ratio_770_to_715": length_ratio**2,
        "loss_ratio_770_to_715": {"prediction": pred_ratio, "observed": high[1]/low[1],
            "reported_interval_corner_range": [high[0]/low[2],high[2]/low[0]],
            "power_implied_by_two_centers": math.log(low[1]/high[1])/math.log(length_ratio)},
        "loss_at_770_using_715_as_only_normalization": [x*pred_ratio for x in low],
        "mixture_gad_over_gdd": {"few_body": 1.5*few["a_ad_over_a"]/few["a_dd_over_a"],
                                "from_two_correlated_fits": 1.5*mixture["ad_over_a"]/mixture["dd_over_a_LHY"]},
        "dilute_test_atom_potential_slope_per_trap_V": 1-3*few["a_ad_over_a"]/few["a_dd_over_a"]
    }


def compare(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(compare(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(compare(i, j) for i,j in zip(x,y))
    return math.isclose(x, y, rel_tol=2e-9, abs_tol=1e-10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    file=HERE/"results.json"
    if parser.parse_args().check:
        assert compare(result,json.loads(file.read_text(encoding="utf-8")))
        print("3548 RF, expansion and loss holdouts OK")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
