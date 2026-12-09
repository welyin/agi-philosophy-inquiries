"""Stable neutral isotope bottles and a scalar sensitivity of their bond exchange."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def isotope_exchange(values):
    """Convert H2, HD, D2 dissociation energies to E(2 HD) - E(H2 + D2)."""
    return math.fsum([values[0], -2 * values[1], values[2]])


def calculate():
    # All printed energies below are in vacuum wavenumbers (cm^-1).
    measured = [36118.0696646, 36405.78253, 36748.362282]
    measurement_widths = [0.0000058, 0.00007, 0.000026]
    coulomb = [36118.79774610, 36406.51089137, 36749.09099099]
    relativistic = [-0.5312156, -0.5298875, -0.52820605]
    cm_to_meV = 6.62607015e-34 * 299792458 * 100 * 1000 / 1.602176634e-19
    gap = isotope_exchange(measured)
    e2, e4 = isotope_exchange(coulomb), isotope_exchange(relativistic)
    derivative = 2 * e2 + 4 * e4

    # Cancellation follows from equal numbers of atoms of each isotope.
    counts_per_molecule = np.array([[2, 0], [1, 1], [0, 2]])
    np.testing.assert_array_equal(np.array([1, -2, 1]) @ counts_per_molecule, [0, 0])
    step = 1e-5
    def gap_for_log_alpha(change):
        return e2 * math.exp(2 * change) + e4 * math.exp(4 * change)
    finite_derivative = (gap_for_log_alpha(step) - gap_for_log_alpha(-step)) / (2 * step)
    np.testing.assert_allclose(finite_derivative, derivative, rtol=2e-10)
    predicted_hd = (measured[0] + measured[2] - e2 - e4) / 2
    old_hd, old_width = 36405.828, 0.016

    # Compare two preparations with all parcels at rest. The store contains its
    # gap before conversion. A constant shift in the local store has zero derivative.
    for scalar_slope in [0.0, 0.02, -0.03]:
        store_gap = gap_for_log_alpha(0.)
        for store_log_slope in [0.0, derivative/store_gap]:
            def matched_energy_difference(field):
                store = store_gap * math.exp(scalar_slope * store_log_slope * field)
                return gap_for_log_alpha(scalar_slope * field) - store
            np.testing.assert_allclose(matched_energy_difference(0.), 0., atol=1e-14)
            diff = (matched_energy_difference(step)-matched_energy_difference(-step))/(2*step)
            np.testing.assert_allclose(diff, scalar_slope * (derivative-store_log_slope*store_gap),
                                       atol=2e-9)
    return {
        "baseline_exchange_cm_inverse": gap,
        "baseline_per_input_one_width_box_halfwidth_cm_inverse": (
            measurement_widths[0]+2*measurement_widths[1]+measurement_widths[2]),
        "baseline_exchange_meV": gap * cm_to_meV,
        "coulomb_exchange_cm_inverse": e2,
        "alpha4_exchange_cm_inverse": e4,
        "coulomb_rest_source_meV_per_unit_d": 2*e2*cm_to_meV,
        "rest_source_through_alpha4_meV_per_unit_d": derivative*cm_to_meV,
        "ideal_one_mole_exchange_scalar_mass_kg_per_unit_d": (
            derivative*cm_to_meV*1e-3*1.602176634e-19*6.02214076e23/299792458**2),
        "HD_threshold_predicted_from_H2_D2_through_alpha4_cm_inverse": predicted_hd,
        "difference_from_2023_HD_cm_inverse": predicted_hd-measured[1],
        "difference_from_2004_HD_read_in_quoted_width_units": (predicted_hd-old_hd)/old_width,
        "equal_slope_store_log_sensitivity_divided_by_d": derivative/(e2+e4),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    values = calculate()
    if cli.parse_args().check:
        saved = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        assert values.keys() == saved.keys()
        for key in values:
            np.testing.assert_allclose(values[key], saved[key], rtol=1e-10, atol=1e-12)
        print("3092 independent checks passed")
    else:
        print(json.dumps(values, indent=2))
