"""Predict low-temperature heat and the thermoelastic response from ultrasonic inputs."""
import argparse
from itertools import product
import json
from math import expm1, pi
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_B, N_A, H = 1.380649e-23, 6.02214076e23, 6.62607015e-34


def low_temperature_molar_volume(cfg):
    old = json.loads((HERE.parent / "2224/inputs.json").read_bytes())
    spacing = old["W04_d220_fm"][0] * 1e-15
    last = cfg["last_measured_K"]
    relative = 1 + sum(a*t/expm1(t/last) for a,t in
                       zip(cfg["length_coefficients_m_per_K"],cfg["oscillator_temperatures_K"])) / cfg["length_at_zero_m"]
    relative *= 1 + (cfg["reference_temperature_K"]-last)*cfg["near_room_linear_expansion_per_K"]
    return N_A * (np.sqrt(8)*spacing/relative)**3 / 8


def angular_grid(order):
    z, weights = np.polynomial.legendre.leggauss(order)
    azimuth = np.arange(2*order)*pi/order
    radius = np.sqrt(1-z[:,None]**2)
    x, y = radius*np.cos(azimuth), radius*np.sin(azimuth)
    dirs = np.stack([x,y,np.broadcast_to(z[:,None],x.shape)],axis=-1)
    return dirs, np.broadcast_to(weights[:,None]/(4*order), x.shape)


def christoffel(c, dirs):
    longitudinal, cross, shear = c
    outer = dirs[..., :,None] * dirs[...,None,:]
    return ((cross+shear)*outer
            + np.eye(3)*(shear+(longitudinal-cross-2*shear)*dirs**2)[...,None,:])


def acoustic(c, dc, volume, mass, grid):
    dirs, w = grid
    stiff, vectors = np.linalg.eigh(christoffel(c,dirs))
    assert np.min(stiff)>0
    slopes = (vectors*(christoffel(dc,dirs) @ vectors)).sum(axis=-2)
    bulk = (c[0]+2*c[1])/3
    speeds = np.sqrt(stiff*1e9/(mass/volume))
    inverse_cubes = w[...,None]/speeds**3
    beta = 2*pi*pi/15 * K_B**4/(H/(2*pi))**3 * volume * inverse_cubes.sum()
    gruneisen = (inverse_cubes*(bulk*slopes/(2*stiff)-1/6)).sum()/inverse_cubes.sum()
    return float(beta*1e6), float(gruneisen)


def transfer_budget(c, dc, frac, v, v_budget, m, grid):
    # Independent bulk, tetragonal and simple shear bounds enlarge the original box.
    lower,upper = c*(1-frac), c*(1+frac)
    soft = (lower[0]+2*lower[1])/3, (lower[0]-upper[1])/2, lower[2]
    hard = (upper[0]+2*upper[1])/3, (upper[0]-lower[1])/2, upper[2]
    def beta_endpoint(coordinates,volume):
        bulk, tetr, shear = coordinates
        return acoustic([bulk+4*tetr/3,bulk-2*tetr/3,shear],dc,volume,m,grid)[0]
    return [beta_endpoint(hard,v*(1+v_budget)), beta_endpoint(soft,v*(1-v_budget))]


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    c = np.array(cfg["swyt_4p2K_c11_c12_c44_GPa"])
    dc = np.array(cfg["swyt_77K_pressure_slopes"])
    vol = low_temperature_molar_volume(cfg["cell_transfer"])
    data = cfg["calorimeter_table_I_II"]
    m = data["natural"][0]*1e-3
    grids = [angular_grid(n) for n in (24,48)]
    first, fine = [acoustic(c,dc,vol,m,g) for g in grids]
    assert np.max(np.abs(np.array(first)-fine)) < 2e-7
    grid = grids[-1]
    beta, gamma = fine
    assert np.allclose(np.linalg.eigvalsh(christoffel([180,60,60],grid[0])),[60,60,180])
    gamma77 = acoustic(cfg["swyt_77K_c11_c12_c44_GPa"],dc,vol,m,grid)[1]
    theta = (12*pi**4*K_B*N_A/(5*beta*1e-6))**(1/3)
    assert abs(gamma77 - cfg["swyt_table30_77K_acoustic_gruneisen"]) < .005
    assert abs(theta - cfg["swyt_table32_4p2K_acoustic_Debye_K"]) < .5
    def pressure_variant(p):
        bulk = (c[0]+2*c[1])/3
        vp = vol*np.exp(-p/bulk)
        return acoustic(c+p*dc,dc,vp,m,grid)[0]
    dp = .0001
    dlog = (np.log(pressure_variant(dp))-np.log(pressure_variant(-dp)))/(2*dp)
    bulk = (c[0]+2*c[1])/3
    assert abs(-bulk*dlog/3 - gamma) < 1e-8
    # Only the pressure dependence of the off-diagonal shear stiffness is changed.
    alt = acoustic(c,dc+[0,0,-1],vol,m,grid)
    assert alt[0] == beta and alt[1] < gamma
    heat_range = transfer_budget(c, dc, np.array(cfg["swyt_fractional_c_budget"]),
                                 vol,cfg["cell_transfer"]["molar_volume_transfer_fraction_budget"],m,grid)
    slope_box = [acoustic(c,dc*(1+np.array(s)*cfg["swyt_fractional_pressure_slope_budget"]),
                          vol,m,grids[0])[1] for s in product((-1,1),repeat=3)]
    out = {}
    common_lower, common_upper = [], []
    for material,(mass,b,err) in data.items():
        factor = (mass/data["natural"][0])**1.5
        common_lower.append((b-err)/factor)
        common_upper.append((b+err)/factor)
        out[material] = {"predicted":round(beta*factor,6), "printed":b, "fit_half_width":err,
                         "elastic_and_volume_box":[round(x*factor,6) for x in heat_range]}
    holdouts = []
    for t,observed,u in cfg["length_holdouts_T_alpha_uncertainty_in_nanounits"]:
        alpha = gamma*beta*1e-6*t**3/(3*bulk*1e9*vol)*1e9
        holdouts.append([t,round(alpha,6),observed,u])
    assert abs(holdouts[0][1]-holdouts[0][2]) < holdouts[0][3]
    assert holdouts[1][1] > 0 > holdouts[1][2]+holdouts[1][3]
    lower, upper = max(common_lower), min(common_upper)
    extra = max(0, (lower-upper)/(lower+upper))
    assert lower*(1-extra) <= upper*(1+extra) + 1e-12
    relative_stiffness = ((data["Si30"][0]/data["Si28"][0]) /
                          (data["Si30"][1]/data["Si28"][1])**(2/3))
    return {"cryogenic_molar_volume_cm3":round(vol*1e6,7),
            "heat_coefficients_microjoule_mol_K4":out,
            "common_natural_beta_required_max_lower_min_upper":[round(lower,6),round(upper,6)],
            "smallest_relative_widening_of_each_fit_box_for_free_common_scale":round(extra,8),
            "effective_modulus_ratio_Si30_to_Si28_if_only_uniform_stiffness_changes":round(relative_stiffness,8),
            "acoustic_Debye_K":round(theta,4), "separate_77K_check":round(gamma77,7),
            "low_temperature_acoustic_gamma":round(gamma,7),
            "crystal_volume_picoliters_per_millijoule_in_local_lattice_equilibrium":round(gamma/bulk*1e3,7),
            "gamma_at_fixed_elastic_tensor_pressure_slopes_box":[round(min(slope_box),6),round(max(slope_box),6)],
            "alternative_with_same_cold_compression_beta_and_changed_shear_slope":round(alt[1],7),
            "linear_expansion_in_nanounits_T_predicted_observed_halfwidth":holdouts}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("2226 verified thermal holdouts from elastic modes, pressure derivative and shear countermodel.")
    else:
        print(json.dumps(result,indent=2))
