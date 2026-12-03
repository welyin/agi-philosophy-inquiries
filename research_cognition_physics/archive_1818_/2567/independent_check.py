"""Independent proper-clock and null-ray response on a local scalar plane-wave core."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rnd(x):
    x = round(float(x), 10)
    return x if x else 0.0


def calculate():
    omega, fprime, wave_number, amplitude = 1.5, 1.0, 4.0, 0.01
    f = fprime ** 2 / (2 * omega ** 2)
    # a=1, a'=0 at the central calibration event in local Rosen coordinates.
    dv_phi = amplitude * wave_number
    xi_v = 0.17
    gauge_results = [fprime * dv_phi,
                     fprime * (dv_phi - fprime * xi_v) + 0.5 * fprime ** 2 * (2 * xi_v)]
    assert np.allclose(gauge_results, dv_phi)
    h_uu = 2 * fprime * amplitude / (f * wave_number)
    chi = math.log(2)
    metric = np.array([[h_uu, -1.0], [-1.0, 0.0]])
    forward_ray = np.array([0.0, math.sqrt(2)])
    opposite_ray = np.array([math.sqrt(2), h_uu / math.sqrt(2)])
    e0 = (forward_ray + opposite_ray) / 2
    ez = (forward_ray - opposite_ray) / 2
    second_clock = math.cosh(chi) * e0 + math.sinh(chi) * ez
    assert np.allclose([e0 @ metric @ e0, second_clock @ metric @ second_clock,
                        e0 @ metric @ second_clock], [-1.0, -1.0, -math.cosh(chi)])
    gradient = np.array([fprime, dv_phi])
    a, b = gradient @ e0, gradient @ second_clock
    residual = b - math.exp(-chi) * a
    assert np.isclose(residual / math.sinh(chi), gradient @ forward_ray)
    single_copy_boost = -math.log(a / (fprime / math.sqrt(2)))
    matched_a = fprime / math.sqrt(2) * math.exp(-single_copy_boost)
    assert np.isclose(a, matched_a)
    # Proper-time central slope error with |D'|<=L, endpoint errors <=e_phi.
    width, slope_lipschitz, meter_error = 0.04, 0.1, 1e-5
    eps_d = slope_lipschitz * width / 4 + 2 * meter_error / width
    eps_chi = 0.002
    null_threshold = eps_d * (1 + math.exp(-chi)) + math.exp(-chi) * math.expm1(eps_chi)
    assert residual > 2 * null_threshold
    # Real scalar pulse sin(kv) sampled at the two endpoints on a single affine ray.
    ray_width = 0.2
    secant = 2 * amplitude * math.sin(wave_number * ray_width / 2) / ray_width
    blind_width = 2 * math.pi / wave_number
    blind_secant = 2 * amplitude * math.sin(wave_number * blind_width / 2) / blind_width
    return {
        "core": {"at_u": 0.7, "omega": omega, "f": rnd(f), "phi_prime": fprime},
        "input_model_not_measurement": {"amplitude": amplitude, "k_v": wave_number,
                                        "relative_clock_rapidity": rnd(chi), "h_uu_at_node": rnd(h_uu)},
        "delta_X_two_coordinate_descriptions": [rnd(x) for x in gauge_results],
        "null_derivative_from_clocks": rnd(residual / math.sinh(chi)),
        "proper_rate_A_in_point_model": rnd(a), "proper_rate_B_in_point_model": rnd(b),
        "zero_wave_boost_matching_first_clock": rnd(single_copy_boost),
        "two_clock_residual": rnd(residual),
        "zero_wave_second_clock_after_first_matched": rnd(math.exp(-chi) * matched_a),
        "finite_slope_per_clock_error_bound": rnd(eps_d),
        "zero_wave_residual_max_for_given_errors": rnd(null_threshold),
        "affine_ray_width": ray_width, "affine_scalar_secant": rnd(secant),
        "blind_width": rnd(blind_width), "secant_at_blind_width": rnd(blind_secant)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(calculate(), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != data:
            raise SystemExit("stored results differ")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
    print("PASS 2567 independent " + hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
