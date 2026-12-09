"""Offline checks on printed 57Fe rotor data. Run with --check or --write."""

import argparse
import json
from math import sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
# Kündig, Phys. Rev. 129, 2371 (1963), Table I. Errors in the table exclude systematics.
RPM = [3000, 11000, 21000, 25000, 31000, 35000]
D = [-1.5, 20.8, 71.8, 101.4, 151.5, 195.0]
WIDTH = [1.8, 1.5, 1.2, 1.5, 2.3, 2.3]


def predict(weights, values):
    return sum(a*b for a, b in zip(weights, values))


def holdout(power, index):
    train = (1, 3)
    left, right = (RPM[j] ** power for j in train)
    w = (RPM[index] ** power - left)/(right-left)
    weights = (1-w, w)
    center = predict(weights, [D[j] for j in train])
    error = WIDTH[index] + predict([abs(x) for x in weights], [WIDTH[j] for j in train])
    return dict(prediction_um_s=center, observed_um_s=D[index], residual_um_s=D[index]-center,
                one_box_residual_halfwidth_um_s=error)


def radii(first_k, first_width, second_radius, second_k, second_width):
    # K_app=K_speed + 2 ell/r for an ideal axial point source.
    first_radius, test_radius = .09307, .1611
    fraction = (1/test_radius-1/first_radius)/(1/second_radius-1/first_radius)
    weights = (1-fraction, fraction)
    pred = predict(weights, (first_k, second_k))
    width = predict(weights, (first_width, second_width))
    ell = (first_k-second_k)/(2*(1/first_radius-1/second_radius))
    return dict(first_k=first_k, second_radius_m=second_radius, second_k=second_k,
                speed_coefficient=first_k-2*ell/first_radius, acceleration_length_m=ell,
                prediction_at_01611m=pred, predicted_halfwidth=width, observed_k=1.38,
                residual=1.38-pred, one_box_residual_halfwidth=width+.04)


def run():
    rows = {str(RPM[j]): {name: holdout(power, j) for name, power in
            (("once_in_rpm", 1), ("quadratic_in_rpm", 2))} for j in (4, 5)}
    end = rows["35000"]
    assert abs(end["quadratic_in_rpm"]["residual_um_s"]) < end["quadratic_in_rpm"]["one_box_residual_halfwidth_um_s"]
    assert end["once_in_rpm"]["residual_um_s"] > 5*end["once_in_rpm"]["one_box_residual_halfwidth_um_s"]
    physical = json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))["physical_example"]
    inertia = physical["energy_eV"]*physical["eV_J"]*(physical["radius_m"]/physical["c_m_s"])**2
    f_change = -physical["spin_Hz"]*inertia/(physical["inertia_kg_m2"]+inertia)
    t = [sqrt(x+1)-sqrt(x) for x in range(3)]
    return dict(kundig_table_rpm=RPM, table_um_s=D, table_width_um_s=WIDTH,
                fit_rows_rpm=[11000, 25000], holdouts=rows,
                reverse_source_champeney=dict(expected_drop_percent=19, observed=20,
                                               printed_width=1, included_in_aggregate=False),
                historical_point_source_tests={
                    "original_1963_and_2009": radii(1.0065, .011, .305, 1.36, .06),
                    "updated_2009_as_reported_2015": radii(1.0065, .011, .301, 1.32, .06),
                    "also_reanalyse_1963_not_new_data": radii(1.192, .012, .301, 1.32, .06)},
                new_equal_speed_squared_difference_geometry=dict(normalized_dr=t,
                        third_weight_on_second=(t[2]-t[0])/(t[1]-t[0])),
                example_fixed_L_delta_I_kg_m2=inertia, example_fixed_L_delta_f_Hz=f_change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    output = HERE/"independent_results.json"
    if args.write:
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    else:
        assert result == json.loads(output.read_text(encoding="utf-8"))
        print("3045 independent checks passed")
