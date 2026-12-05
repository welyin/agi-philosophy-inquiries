"""Finite-bin, inclusive branch-ratio test for a common neutral current."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def two_body(w, a, b):
    radicand = (w - a - b) * (w + a + b) * (w + a - b) * (w - a + b)
    return np.sqrt(np.maximum(0.0, radicand)) / (8 * math.pi * w**2)


class PhaseSpace:
    def __init__(self, order):
        self.points, self.weights = np.polynomial.legendre.leggauss(order)
        angle = (1 + self.points) * math.pi / 4
        self.mass_fraction = np.sin(angle)**2
        self.dmass_weight = math.pi / 4 * self.weights * np.sin(2 * angle)

    def identical_ordered(self, n, energy, mass):
        """Ordered invariant phase volume, without an identical-particle divisor."""
        if n == 2:
            return two_body(energy, mass, mass)
        w = np.asarray(energy)[..., None]
        excess = w - n * mass
        daughter = (n - 1) * mass + excess * self.mass_fraction
        daughter_density = self.identical_ordered(n - 1, daughter, mass)
        jacobian = daughter / math.pi * excess * self.dmass_weight
        return np.sum(two_body(w, daughter, mass) * daughter_density * jacobian, axis=-1)

    def bin_integrals(self, center, half_width, light, heavy, first, slope):
        energy = center + self.points * half_width
        # Effective uniform exposure in W. An overall exposure per bin cancels.
        flux_weights = self.weights / (4 * energy)
        phi2 = two_body(energy, heavy, heavy)
        phi6 = np.array([self.identical_ordered(6, w, light) for w in energy])
        six = phi6 / math.factorial(6)
        shape = 1 + slope * (energy**2 - first**2)
        return np.array([
            np.dot(flux_weights, phi2 * 2 * (energy**2 - 4 * heavy**2)),
            np.dot(flux_weights, phi2 * 2 * energy**2),
            np.dot(flux_weights, six),
            np.dot(flux_weights, six * shape**2),
        ])


def rounded(values):
    return [float(f"{value:.11g}") for value in values]


def run():
    cfg = read("inputs.json")
    original = read(cfg["mass_and_original_source"])
    gap = read(cfg["payment_receipt"])["delivered_line"]
    light, heavy = original["positive_masses_scalar_dirac"]
    assert original["periodic_box_length_over_2pi"] == 1
    assert math.isclose(gap, 2 * math.sqrt(2) - 2 * math.sqrt(1 + 1 / 1.1**2),
                        abs_tol=1e-11)
    assert heavy * 2 == light * 6
    initial = original["ring_count"] * 2 * math.sqrt(2)
    bins = [initial + count * gap for count in cfg["number_of_paid_gap_transfers"]]
    estimates = []
    for order in cfg["quadrature_orders"]:
        volume = PhaseSpace(order)
        estimates.append(np.stack([
            volume.bin_integrals(w, cfg["half_width_in_light_mass_units"], light, heavy,
                                 initial, cfg["local_derivative_slope_per_mass_squared"])
            for w in bins]))
    fine = estimates[-1]
    assert np.max(np.abs(estimates[0] / fine - 1)) < 1e-8
    # Independent absolute normalization from the massless invariant phase volume.
    n, w = 6, 8.
    analytic = w**(2 * n - 4) / (2 * (4 * math.pi)**(2 * n - 3)
                                  * math.factorial(n-1) * math.factorial(n-2))
    assert abs(volume.identical_ordered(n, w, 0.) / analytic - 1) < 1e-10
    ratios = fine[:, :2] / fine[:, 2:3]
    shapes = ratios / ratios[0]
    even, odd = shapes.T
    even_fraction = cfg["scalar_fraction_of_window_zero_heavy_counts_for_example"]
    mixture = even_fraction * even + (1 - even_fraction) * odd
    third_slope = (even[2] - odd[2]) / (even[1] - odd[1])
    third_intercept = odd[2] - third_slope * odd[1]
    assert math.isclose(third_intercept + third_slope * mixture[1], mixture[2])
    # Overall six-body coefficient is retuned only once in the derivative competitor.
    rescale_g6 = math.sqrt(fine[0, 2] / fine[0, 3])
    changed_even = ratios[:, 0] * fine[:, 2] / (fine[:, 3] * rescale_g6**2) / ratios[0, 0]
    assert np.isclose(changed_even[0], 1.) and changed_even[1] < min(even[1], odd[1])
    # All positive common incident distributions in each bin, including spectral lines.
    # Increasing numerator and denominator give rigorous outer enclosures separately.
    low, high = [], []
    for w0 in bins[:2]:
        ends = w0 + cfg["half_width_in_light_mass_units"] * np.array([-1., 1.])
        phi2 = two_body(ends, heavy, heavy)
        even_num = 2 * (ends**2 - 4 * heavy**2) * phi2
        odd_num = 2 * ends**2 * phi2
        den = np.array([volume.identical_ordered(6, w, light) for w in ends]) / math.factorial(6)
        der = den * (1 + cfg["local_derivative_slope_per_mass_squared"] * (ends**2-initial**2))**2
        assert der[0] > 0 and den[0] > 0
        low.append(np.array([even_num[0]/den[1], odd_num[0]/den[1], even_num[0]/der[1]]))
        high.append(np.array([even_num[1]/den[0], odd_num[1]/den[0], even_num[1]/der[0]]))
    rough_lo, rough_hi = low[1] / high[0], high[1] / low[0]
    arbitrary_exposure = [min(rough_lo[:2]), max(rough_hi[:2])]
    derivative_exposure = [rough_lo[2], rough_hi[2]]
    assert derivative_exposure[1] < arbitrary_exposure[0]
    qs = np.array(cfg["near_threshold_excesses"])
    ws = qs + 6 * light
    two = two_body(ws, heavy, heavy)
    six = np.array([volume.identical_ordered(6, w0, light) for w0 in ws])
    threshold_terms = [two * (ws**2 - 4 * heavy**2) / ws, two * ws, six / ws]
    slopes = [math.log(term[1] / term[0]) / math.log(qs[1] / qs[0])
              for term in threshold_terms]
    assert max(abs(np.array(slopes) - np.array([1.5, .5, 6.5]))) < .001
    return {
        "centers": rounded(bins), "gap": gap,
        "bin_averages_without_couplings": {
            "heavy_scalar": rounded(fine[:, 0]), "heavy_pseudoscalar": rounded(fine[:, 1]),
            "six_light": rounded(fine[:, 2]), "six_light_with_derivative": rounded(fine[:, 3])},
        "ratios_normalized_to_first_bin": {
            "scalar": rounded(even), "pseudoscalar": rounded(odd),
            "mixture_example": rounded(mixture), "scalar_derivative_competitor": rounded(changed_even)},
        "first_bin_six_scalar_amplitude_rescaling_in_competitor": float(f"{rescale_g6:.11g}"),
        "second_bin_full_pure_model_separation": float(f"{abs(even[1]-odd[1]):.11g}"),
        "absolute_second_bin_error_to_scalar_fraction_amplification": float(f"{1/abs(even[1]-odd[1]):.11g}"),
        "third_bin_linear_prediction": rounded([third_intercept, third_slope]),
        "any_common_exposure_second_over_first_outer_bounds": {
            "constant_family": rounded(arbitrary_exposure),
            "derivative_competitor": rounded(derivative_exposure)},
        "near_threshold_log_slopes_scalar_pseudoscalar_six": rounded(slopes),
        "two_orders_all_integrals_relative_difference_below": 1e-8,
        "massless_absolute_normalization_relative_difference_below": 1e-10}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = run()
    wire = json.dumps(result, indent=2) + "\n"
    if check:
        assert result == read("results.json")
    else:
        (HERE / "results.json").write_text(wire, encoding="utf-8")
    print("1903 main", hashlib.sha256(wire.encode()).hexdigest()[:12])
