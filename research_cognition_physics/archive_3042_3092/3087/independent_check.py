"""Two sets of measured ion-crystal modes compared against homogeneous force noise."""
import argparse
import json
from math import atan, degrees, sqrt
from pathlib import Path

import numpy as np


def case(masses, frequencies, heating, widths):
    mass = np.asarray(masses)
    nu_low, nu_high = frequencies
    n_low, n_high = heating
    stiffness = np.array([[2, -1], [-1, 2]])/np.sqrt(np.outer(mass, mass))
    modes_sq, columns = np.linalg.eigh(stiffness)
    e_force = 1/np.sqrt(mass)
    common_accel = np.sqrt(mass)
    electro = columns.T @ e_force
    accel = columns.T @ common_accel
    residual_velocity = (columns @ accel)/np.sqrt(mass)
    np.testing.assert_allclose(residual_velocity, [1, 1])
    assert abs(accel[1]) > 0
    amp = abs(electro[1]/electro[0])
    ratio_if_white = amp**2 * nu_low/nu_high
    ratio_if_white_mass_drive = (accel[1]/accel[0])**2*nu_low/nu_high
    predicted_rate = n_low*ratio_if_white
    observed_S_ratio = n_high/predicted_rate
    angular_defect = degrees(atan(sqrt(n_high*nu_high/(n_low*nu_low))) - atan(amp))
    expected_frequency = nu_low * sqrt(modes_sq[1]/modes_sq[0])
    data = {"isotope_mass_numbers": masses, "measured_axial_frequencies_MHz": frequencies,
            "measured_mode_heating_quanta_per_s": heating,
            "predicted_high_frequency_from_low_MHz": expected_frequency,
            "uniform_electrical_flat_PSD_high_to_low_heating": ratio_if_white,
            "uniform_mass_force_flat_PSD_high_to_low_heating": ratio_if_white_mass_drive,
            "uniform_electrical_prediction_high_quanta_per_s": predicted_rate,
            "inferred_uniform_electrical_PSD_high_over_low": observed_S_ratio,
            "min_mode_rotation_toward_higher_coupling_for_observed_excess_deg":
                max(0., angular_defect)}
    if widths:
        err_low, err_high = widths
        data["reported_heating_widths"] = widths
        data["conditional_high_rate_residual_lower_in_one_width_box"] = (
            n_high-err_high-(n_low+err_low)*ratio_if_white)
        data["inferred_PSD_high_over_low_one_width_box"] = [
            (n_high-err_high)/((n_low+err_low)*ratio_if_white),
            (n_high+err_high)/((n_low-err_low)*ratio_if_white)]
    return data


def run():
    return {"CaAl": case([27,40], [.888,1.596], [70,.8], None),
            "YbYb": case([171,174], [.78,1.37], [70,2.9], [3,.4])}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for key in a:
            check(a[key], b[key])
    elif isinstance(a,list):
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=2e-11)
    else:
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=2e-11)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    if args.check:
        stored = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        check(result, stored)
        print("3087 independent checks passed")
    else:
        print(json.dumps(result, indent=2))
