"""Compare the gravitational-gradient correction with actual qBounce readouts."""
import argparse
import importlib.util
import json
from math import pi
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def moments(a):
    mom = [1.]
    for j in range(1, 5):
        quantum = j*(j-1)*(j-2)*mom[j-3]/2 if j >= 3 else 0
        mom.append((2*j*a*mom[j-1]+quantum)/(2*j+1))
    return mom


def run():
    cfg = read(HERE/"inputs.json")
    neutron = read(HERE/cfg["neutron"])
    space = read(HERE/cfg["spatial"])
    spec = importlib.util.spec_from_file_location("bouncer_2141", HERE/cfg["airy_solver"])
    solver = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(solver)
    roots = solver.airy_zeros(neutron)
    g, m, h = [neutron[k] for k in ["corner_cube_g_m_s2","neutron_inertial_mass_kg","planck_J_s"]]
    ell = ((h/(2*pi))**2/(2*m*m*g))**(1/3)
    radius = cfg["radius_m"]
    s = ell/radius
    hz = m*g*ell/h
    gradient = -2*g/radius
    a_start, width = cfg["partition_start_ell"], cfg["partition_width_ell"]
    q = 1/(1+s*(a_start+width))
    ims = (pi/(2*width))**2
    min_ext = a_start/(1+s*a_start)
    # For neighboring higher Airy zeros, the Dirichlet Wirtinger inequality over
    # two zeros gives pi^2 <= (next-zero spacing)^2 * next-zero.
    assert .75**2*(roots[-1]+.75) < pi**2
    next_lb = roots[1:]+[roots[-1]+.75]
    isolated = cfg["spectral_exclusion_radius"]
    levels = []
    for i,a in enumerate(roots):
        mom = moments(a)
        assert abs(mom[2]-8*a*a/15) < 2e-13
        assert min(min_ext,q**(2/3)*next_lb[i])-ims > a+isolated
        assert (i == 0 or roots[i-1] < a-s*mom[2]-isolated)
        bias = s*s*mom[3]
        variance = s*s*mom[4]
        error = hz*(bias + variance/isolated)
        levels.append({"n":i+1, "Airy_root":a, "mean_z2_m2":ell**2*mom[2],
                       "first_order_spherical_shift_Hz":-hz*s*mom[2],
                       "exact_spherical_error_bound_Hz":error,
                       "turning_height_first_order_delta_m":ell*s*(a*a-mom[2])})
    transitions = {}
    for lo,hi in cfg["transitions"]:
        l,u = levels[lo-1],levels[hi-1]
        key = f"{lo}-{hi}"
        diff = u["Airy_root"] - l["Airy_root"]
        coefficient = (4*m*ell**2/(15*h))*(u["Airy_root"]**2-l["Airy_root"]**2)
        shift = coefficient*gradient
        assert abs(shift-(u["first_order_spherical_shift_Hz"]-l["first_order_spherical_shift_Hz"])) < 1e-22
        transitions[key] = {"delta_Airy":diff,"linear_Hz":hz*diff,
                            "sensitivity_Hz_per_s_minus2":coefficient,"earth_delta_Hz":shift,
                            "exact_spherical_error_bound_Hz":u["exact_spherical_error_bound_Hz"]
                                +l["exact_spherical_error_bound_Hz"]}
    combinations = {}
    for lhs,rhs in cfg["combinations"]:
        a,b=transitions[lhs],transitions[rhs]
        k=b["delta_Airy"]/a["delta_Airy"]
        shift=b["earth_delta_Hz"]-k*a["earth_delta_Hz"]
        err=b["exact_spherical_error_bound_Hz"]+k*a["exact_spherical_error_bound_Hz"]
        min_magnitude=(1-cfg["local_gradient_fraction_for_future_threshold"])*abs(shift)
        combinations[rhs+" minus k times "+lhs]={"k":k,"predicted_Hz":shift,
          "coefficient_Hz_per_s_minus2":shift/gradient,"spherical_error_upper_Hz":err,
          "ideal_same_measurement_band_halfwidth_below_Hz":(abs(shift)-err)/2,
          "future_10pct_gradient_halfwidth_below_Hz":(min_magnitude-err)/2,
          "future_equal_error_per_transition_below_Hz":(min_magnitude-err)/(2*(1+k))}
    combo=next(iter(combinations.values()))
    k=combo["k"]
    fits=[]
    for pair in cfg["free_center_fits_13_14"]:
        f1,f2=pair["centers"]
        low1,low2=pair["minus_widths"]
        up1,up2=pair["plus_widths"]
        mid=f2-k*f1
        fits.append({"name":pair["name"],"contrast_Hz":mid,
                     "published_widths_rectangular_image_Hz":[mid-low2-k*up1,mid+up2+k*low1]})
    line=transitions["1-6"]
    center,e=neutron["2021_reported_16_Hz_and_width"]
    old_g_width = space["corner_cube_width_m_s2"]
    return {"ell_m":ell,"s_ell_over_R":s,"energy_scale_Hz":hz,"Gamma_model_s_minus2":gradient,
      "levels":levels,"transitions":transitions,"combinations":combinations,
      "actual_2015_free_centers":fits,
      "actual_2021_16":{"observed_Hz":center,"published_width_Hz":e,
          "width_over_model_split":e/abs(line["earth_delta_Hz"]),
          "signed_linear_residual_Hz":center-line["linear_Hz"],
          "corner_cube_one_width_contribution_Hz":(2/3)*line["linear_Hz"]*old_g_width/g,
          "necessary_g_width_if_alone_for_two_equal_bands_m_s2":
              abs(line["earth_delta_Hz"])*1.5*g/(2*line["linear_Hz"])},
      "height_readout":{"actual_lowest_two_um":space["2005_z1_z2_um"],
        "old_statistical_halfwidths_um":space["2005_statistical_width_um"],
        "old_systematic_halfwidths_um":space["2005_systematic_width_um"],
        "change_of_turning_height_difference_m":
           levels[1]["turning_height_first_order_delta_m"]-levels[0]["turning_height_first_order_delta_m"]},
      "spectral_control":{"IMS_error_dimensionless":ims,"exterior_lower_dimensionless":min_ext,
          "slope_lower_inner":q,"distance_to_rest_used_dimensionless":isolated}}


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true",help="compare with the saved result (default)")
    ans=run()
    target=HERE/"results.json"
    if cli.parse_args().write:
        target.write_text(json.dumps(ans,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    else:
        assert read(target)==ans
    print(json.dumps({k:ans[k] for k in ["combinations","actual_2015_free_centers","actual_2021_16","height_readout"]},indent=2))
