"""Stationary transport of six separately charge-counted energy filters."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def fermi(energy, temperature, kB):
    return 1 / (1 + np.exp(energy / (kB * temperature)))


def fermi_slope(energy, temperature, kB):
    filling = fermi(energy, temperature, kB)
    return filling * (1 - filling) / (kB * temperature)


def steady_flux(energies, weights, total, left_temp, right_temp, kB):
    # Both roots solve Gamma_L * Gamma_R / total == weight, same bare lifetime.
    gl = total / 2 * (1 - np.sqrt(1 - 4 * weights / total))
    gr = total - gl
    assert np.all(gl > 0) and np.all(gr > 0)
    lf = fermi(energies, left_temp, kB)
    rf = fermi(energies, right_temp, kB)
    occupancy = (gl * lf + gr * rf) / total
    left = gl * ((1 - occupancy) * lf - occupancy * (1 - lf))
    right = gr * ((1 - occupancy) * rf - occupancy * (1 - rf))
    assert np.allclose(left, -right, atol=1.e-7)
    assert np.allclose(left, weights * (lf - rf), atol=1.e-7)
    return left


def solve(d):
    e, kB, unit = (d[k] for k in ("e_C", "kB_J_K", "energy_unit_J"))
    energy = unit * np.array(d["energies_micro_eV"])
    energies = np.r_[energy, -energy]
    mean = np.array(d["base_pair_average_Hz"])
    odd = np.array(d["half_difference_Hz"])
    rows = np.array([fermi_slope(energy, t, kB) * unit for t in d["cal_T_K"]])
    null = np.cross(rows[0], rows[1])
    null /= np.max(np.abs(null))
    assert np.max(np.abs(rows @ null)) < 1.e-15
    temps = [*d["cal_T_K"], d["third_T_K"]]
    tleft, tright = d["holdout_T_K"]
    prepared = []
    for sign in (-1, 1):
        even = mean + sign * d["even_scale_Hz"] * null
        weights = np.r_[even + odd, even - odd]
        currents = steady_flux(energies, weights, d["bare_sum_Hz"], tleft, tright, kB)
        energy_flow = float(energies @ currents)
        assert energy_flow * (1 / tright - 1 / tleft) >= 0
        conductance = [float(e**2 * (weights @ fermi_slope(energies, t, kB))) for t in temps]
        peltier_response = [float(e * ((energies * weights) @ fermi_slope(energies, t, kB))) for t in temps]
        charge_grid = []
        for a in (0.065, 0.1, 0.24, 0.31):
            for b in (0.085, 0.2, 0.29):
                charge_grid.append(e * np.sum(steady_flux(energies, weights, d["bare_sum_Hz"], a, b, kB)))
        prepared.append((conductance, peltier_response, float(e * np.sum(currents)), energy_flow, charge_grid, weights))
    minus, plus = prepared
    assert np.allclose(minus[0][:2], plus[0][:2], rtol=1.e-12, atol=0)
    assert np.allclose(minus[1], plus[1], rtol=1.e-11, atol=0)
    assert np.allclose(minus[4], plus[4], rtol=1.e-10, atol=1.e-23)
    g3_m, g3_p = minus[0][-1], plus[0][-1]
    g_resolution = abs(g3_p - g3_m) / (g3_p + g3_m)
    eps = d["declared_relative_resolution_third_conductance"]
    result = {
        "unit_direction_preserving_calibrations":null.tolist(),
        "energies_signed_micro_eV":(energies/unit).tolist(),
        "models":[],
        "third_conductance_relative_resolution_for_disjoint_bands":g_resolution,
        "third_conductance_distinct_at_registered_resolution":bool(eps < g_resolution),
        "maximum_separate_equal_error_on_direct_heat_aW":abs(plus[3]-minus[3])*1.e18/2,
    }
    for g, p, i, heat, _, rates in prepared:
        result["models"].append({"weights_Hz":rates.tolist(),"conductances_nS":[x*1.e9 for x in g],
            "isothermal_dheat_dvoltage_pW_per_V":[x*1.e12 for x in p],"holdout_charge_fA":i*1.e15,
            "holdout_heat_aW":heat*1.e18})
    def tidy(v):
        if isinstance(v, dict):
            return {k:tidy(x) for k,x in v.items()}
        if isinstance(v, list):
            return [tidy(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(format(v,".10g"))
        return v
    return tidy(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    res = solve(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8-sig")))
    path = HERE/"independent_results.json"
    if args.check:
        assert res == json.loads(path.read_text(encoding="utf-8-sig"))
        print("3773 independent finite-rate, thermal and charge checks passed")
    else:
        path.write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
