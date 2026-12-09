"""Reproduce the two crystals' checks offline. All input and output units are explicit."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def dimer_crystal(cu, avogadro):
    p_span = (cu["holdout_pressure_MPa"] - cu["anchor_pressure_MPa"]) / 1000
    slope, ds = cu["uniaxial_thermal_slope_K_GPa"]
    t0, dt0 = cu["anchor_temperature_K"]
    measured, dm = cu["holdout_temperature_K"]
    direct, dd = cu["holdout_all_points_slope_K_GPa"]
    prediction = t0 + slope * p_span
    prediction_error = math.hypot(dt0, ds * p_span)
    molar_volume = math.prod(cu["representative_cell_A"]) * 1e-30 * avogadro / cu["formula_units_per_cell"]
    conversion = cu["heat_capacity_anomaly_J_mol_K"] / (molar_volume * t0) * 1e-9
    return {
        "holdout_prediction_K": prediction,
        "prediction_width_independent_inputs_K": prediction_error,
        "observed_minus_prediction_K": measured - prediction,
        "residual_width_no_covariance_or_pressure_systematics_K": math.hypot(prediction_error, dm),
        "pair_secant_K_GPa": (measured - t0) / p_span,
        "pair_secant_independent_temperature_errors_K_GPa": math.hypot(dt0, dm) / p_span,
        "direct_minus_thermal_slope_K_GPa": direct - slope,
        "combined_slope_width_assuming_independence_K_GPa": math.hypot(dd, ds),
        "reference_molar_volume_cm3_mol": molar_volume * 1e6,
        "equivalent_alpha_a_anomaly_from_direct_pressure_micro_per_K": direct * conversion * 1e6,
        "equivalent_alpha_a_anomaly_from_thermal_slope_micro_per_K": slope * conversion * 1e6,
    }


def response(Ja, Jc, D, wavevector):
    return D + 2 * sum(j * (1 - math.cos(k)) for j, k in zip((Ja, Ja, Jc), wavevector))


def projected_graph_residual(Ja, Jc, D):
    """Rebuild the deformation of E_sat - H_one from all individual bonds."""
    length = 4
    shape = (length,) * 3
    coords = np.array(list(itertools.product(range(length), repeat=3)))
    n = len(coords)
    matrix = np.eye(n) * D
    for site, pos in enumerate(coords):
        for axis, exchange in enumerate((Ja, Ja, Jc)):
            dest = pos.copy()
            dest[axis] = (dest[axis] + 1) % length
            neighbour = np.ravel_multi_index(dest, shape)
            matrix[site, site] += exchange
            matrix[neighbour, neighbour] += exchange
            matrix[site, neighbour] -= exchange
            matrix[neighbour, site] -= exchange
    error = 0.0
    for mode in coords:
        k = 2 * np.pi * mode / length
        state = np.exp(1j * (coords @ k)) / np.sqrt(n)
        error = max(error, np.linalg.norm(matrix @ state - response(Ja, Jc, D, k) * state))
    return float(error)


def nickel_crystal(dtn, constants):
    g = dtn["g_parallel"]
    kb = constants["k_B_J_K"]
    moment = g * constants["mu_B_J_T"]
    mK_T = moment / kb
    c = dtn["c_A"]
    modulus, dmod = dtn["hydrostatic_c_strain_modulus_GPa"]
    young, dyoung = dtn["Young_c_GPa"]
    old = -dtn["ambient_effective_dJc_over_kB_dc_K_A"]
    observed, width = dtn["holdout_sat_field_slope_T_kbar"]
    slope = 4 * old * c * 0.1 / modulus / mK_T
    bounds = [slope * (1 + sign * dyoung / young) * modulus / (modulus - sign * dmod)
              for sign in (-1, 1)]
    target = mK_T * observed
    D, dD = dtn["phase_diagram_fit_dD_K_kbar"]
    Jc, _ = dtn["phase_diagram_fit_dJc_K_kbar"]
    models = {"exchange_only_matching_saturation": (0, target / 4, 0),
              "single_ion_only_matching_saturation": (0, 0, target),
              "two_boundary_fit_rounded": (0, Jc, D)}
    ports = {"uniform": (0, 0, 0), "half_chain": (0, 0, math.pi / 2),
             "staggered": (math.pi,) * 3}
    slopes = {name: {port: round(response(*parameters, k) / mK_T, 10) for port, k in ports.items()}
              for name, parameters in models.items()}
    graph_error = max(projected_graph_residual(*parameters) for parameters in models.values())
    assert graph_error < 1e-12
    assert abs(slopes["exchange_only_matching_saturation"]["staggered"] - observed) < 1e-9
    assert abs(slopes["single_ion_only_matching_saturation"]["uniform"] - observed) < 1e-9
    return {
        "hydrostatic_dc_A_kbar": -0.1 * c / modulus,
        "old_effective_dJc_K_kbar": old * c * 0.1 / modulus,
        "ambient_single_bond_prediction_T_kbar": slope,
        "conditional_input_box_T_kbar": bounds,
        "measured_over_predicted": observed / slope,
        "required_minus_old_energy_slope_K_kbar": mK_T * (observed - slope),
        "minimum_remaining_slope_in_input_box_K_kbar": mK_T * (observed - width - bounds[1]),
        "high_field_volume_per_spin_flip_A3": -moment * observed * 1e22,
        "volume_width_from_measured_slope_only_A3": moment * width * 1e22,
        "single_bond_volume_per_spin_flip_A3": -moment * slope * 1e22,
        "fixed_frequency_resonance_field_slope_T_kbar": slopes,
        "two_boundary_fit_uniform_conditional_width_T_kbar": dD / mK_T,
        "all_64_modes_matrix_identity_at_1e_minus12": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    constants = inputs["constants_SI"]
    report = {"round": 3222, "CuGeO3": dimer_crystal(inputs["CuGeO3"], constants["N_A_mol_inverse"]),
              "DTN": nickel_crystal(inputs["DTN"], constants)}
    result_path = HERE / "results.json"
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if json.loads(result_path.read_text(encoding="utf-8")) != report:
            raise SystemExit("stored results differ")
        print("3222 verified")
    else:
        result_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
