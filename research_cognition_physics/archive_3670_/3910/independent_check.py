"""Independent finite-order isotope, optical, and potential readout check."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(order):
    return [1, order, order * (order - 1), order**3]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def determinant(matrix):
    if len(matrix) == 1:
        return matrix[0][0]
    total = 0
    for index, value in enumerate(matrix[0]):
        minor = [r[:index] + r[index + 1:] for r in matrix[1:]]
        total += (-1)**index * value * determinant(minor)
    return total


def compute(inputs):
    setup, scale = inputs["experiment"], inputs["unit_conversions"]
    T = setup["time_2T_s"] / 2
    wavelength = setup["nominal_laser_wavelength_nm"] * 1e-9
    k = 2 * math.pi / wavelength
    orders = setup["momentum_orders"]
    g = scale["nominal_gravity_m_per_s2"]
    isotope = inputs["rubidium"]
    recoils = [scale["planck_J_s"] / (scale["atomic_mass_unit_kg"] * m * wavelength)
               for m in isotope["mass_u"]]
    maximum_separations = [max(orders) * T * v for v in recoils]
    assert [round(100 * d, 1) for d in maximum_separations] == setup["printed_arm_separations_cm"]
    ordinary = [row(n) for n in orders]
    blind = [-384, 152, -24, 1]
    assert all(dot(r, blind) == 0 for r in ordinary)
    ctrl_order = setup["extra_stark_order"]
    optical = ctrl_order * (ctrl_order - 1)
    augmented = ordinary + [[0, 0, optical, 0]]
    assert determinant(augmented) != 0
    weights = [Fraction(n, 48) for n in [-19, 26, -7]]
    vanish = [dot(weights, col) for col in zip(*ordinary)]
    assert vanish == [0, 1, Fraction(19, 3), 0]
    correction = vanish[2] / optical
    leak = float(correction) * setup["published_control_limit_mrad"]
    # For equal, independent group-mean variances; control-run noise is extra.
    linear_fit_weights = [Fraction(-1, 8), Fraction(0), Fraction(1, 8)]
    conditional_noise_ratio = math.sqrt(dot(weights, weights) / dot(linear_fit_weights, linear_fit_weights))
    fifth_leak = dot(weights, [n**5 for n in orders])
    augmented_fifth = [list(r) + [n**5] for r, n in zip(ordinary, orders)]
    augmented_fifth += [[0, 0, optical, 0, 0], row(16) + [16**5]]
    assert determinant(augmented_fifth) != 0
    # Apparent differential acceleration at the largest order per common
    # axial acceleration curvature a'' in the constant-curvature delta-pulse model.
    geometry_m2 = (maximum_separations[0]**2 - maximum_separations[1]**2) / 48
    q = [n / m for n, m in zip(isotope["neutral_B_minus_L_neutron_numbers"], isotope["mass_u"])]
    eta = leak * 1e-3 / (k * T**2 * g)
    return {
        "round": inputs["round"],
        "predicted_85_then_87_maximum_arm_separation_cm": [100 * d for d in maximum_separations],
        "cubic_potential_to_apparent_delta_acceleration_at_12_order_m2": geometry_m2,
        "common_acceleration_curvature_for_1e_minus12_g_m_inv_s_minus2": 1e-12 * g / geometry_m2,
        "ordinary_orders_blind_parameter_shift": blind,
        "measured_settings_matrix_determinant": determinant(augmented),
        "slope_weights": [str(a) for a in weights],
        "control_subtraction_weight": str(correction),
        "control_limit_slope_mrad_per_order": leak,
        "Stark_contribution_to_modified_slope_in_g": eta,
        "equal_uncorrelated_ordinary_group_noise_sd_ratio_to_linear_fit": conditional_noise_ratio,
        "neutral_B_minus_L_charge_difference_per_u": q[0] - q[1],
        "light_error_in_g_per_unit_test_charge_contrast": eta / abs(q[0] - q[1]),
        "quintic_leak_into_slope": int(fifth_leak),
        "extended_settings_5_columns_determinant": determinant(augmented_fifth),
    }


def equal(a, b):
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], v) for k, v in b.items())
    if isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-24)
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8")))
    target = HERE / "independent_results.json"
    if args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert equal(json.loads(target.read_text(encoding="utf-8")), result)
        print("3910 independent OK")
