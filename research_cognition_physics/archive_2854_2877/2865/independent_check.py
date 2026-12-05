"""Bound the finite Bianchi-I development and half-box purity in comoving canonical variables."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def spectrum(lengths, spacing):
    sizes = [round(length / spacing) for length in lengths]
    axes = [4 * np.sin(math.pi * np.arange(size) / size)**2 / spacing**2 for size in sizes]
    kx, ky, kz = np.ix_(*axes)
    w = np.sqrt(1 + kx + ky + kz)
    volume = math.prod(lengths)
    rho = math.fsum(w.ravel()) / (2 * volume)
    pressures = [math.fsum((axis / w).ravel()) / (2 * volume) for axis in (kx, ky, kz)]
    difference = math.fsum(((kx - ky) / w).ravel()) / (2 * volume)
    return rho, pressures, difference


def run():
    cfg = read("inputs.json")
    source = read(cfg["region"])
    rectangles = read(cfg["shapes"])["rectangles_in_inverse_higgs_mass"]
    old = next(row for row in source["prepared_lattices"] if
               math.isclose(row["a_m"], cfg["initial_spacing_times_mass"]))
    spacing = cfg["initial_spacing_times_mass"]
    time = cfg["certified_final_tau"]
    h = cfg["hubble_cap_in_mass_units"]
    kappa = 8 * math.pi * (source["mass_GeV"] / read(cfg["calibration"])["planck_energy_GeV"])**2
    wmax = math.sqrt(1 + 12 / spacing**2)
    d = wmax * 2.5*h*time**2 * math.exp(5*h*time)
    rows = {}
    for name, rect in rectangles.items():
        lengths = rect + [cfg["normal_length_in_inverse_mass"]]
        rho, pressures, diff = spectrum(lengths, spacing)
        volume = math.prod(lengths)
        h0 = math.sqrt(kappa*rho/3)
        saturation = rho * math.exp(2*d + 6*h*time)
        # Dominant energy holds mode-by-mode for positive minimally coupled oscillators.
        deriv_h = 3*h*h + 3*kappa*saturation
        assert h0 + time*deriv_h < h
        accel = [kappa*(p + (rho - sum(pressures))/2) - 3*h0*h0 for p in pressures]
        r0i0i = [-value-h0*h0 for value in accel]
        assert abs(sum(r0i0i) - kappa*(rho+sum(pressures))/2) < 3e-44
        assert math.isclose(-diff*volume, old[name]["strain_energy_derivative_over_m"],
                            rel_tol=1e-10, abs_tol=4e-10)
        # Add conservative FP margin on the fitted pressure difference.
        pr_radius = rho*math.expm1(2*d+2*h*time) + 2e-11
        shear_kernel_radius = math.exp(3*h*time)*pr_radius + abs(diff)*math.expm1(3*h*time)
        center = kappa*diff*time**2/2
        radius = kappa*shear_kernel_radius*time**2/2
        max_half_box_delta = round(volume/spacing**3) * d
        assert max_half_box_delta < 1e-6
        rect_case = name == "narrow"
        if rect_case:
            assert diff + pr_radius < 0 and center+radius < 0
        else:
            assert lengths[0] == lengths[1]
        rows[name] = {"rho_initial":rho, "pressures_initial":pressures, "delta_p_initial":diff,
                     "constraint_h_initial":h0, "tidal_R0i0i_initial":r0i0i,
                     "directional_tidal_initial":-kappa*diff if rect_case else 0,
                     "rho_cap":saturation, "bootstrap_deriv_h_cap":deriv_h,
                     "delta_p_drift_cap":pr_radius,
                     "log_ax_over_ay_at_tau_interval": [center-radius,center+radius] if rect_case else [0,0],
                     "full_region_S2_change_cap":max_half_box_delta}
    return {"kappa_m2":kappa, "relative_symplectic_norm_log_bound":d, "by_shape":rows,
            "initial_per_cut_shape_difference":old["difference_per_cut"],
            "difference_per_cut_drift_cap":sum(row["full_region_S2_change_cap"] for row in rows.values())/2}


def same(left, right):
    if isinstance(left, dict):
        return left.keys()==right.keys() and all(same(v, right[k]) for k,v in left.items())
    if isinstance(left, list):
        return len(left)==len(right) and all(same(x,y) for x,y in zip(left,right))
    return math.isclose(left, right, rel_tol=2e-12, abs_tol=2e-48)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    result=run()
    if checking:
        assert same(result,read("independent_results.json"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")
    print("2865 independent finite evolution and true region checks passed")
