"""Reconstruct the chip-off microwave echo at fixed bias and test alternate gradients."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def interval(center_error):
    center, error = center_error
    return center - error, center + error


def arm(accelerations, tau, start_position=0, start_velocity=0):
    position, velocity, action = start_position, start_velocity, 0
    for b, dt in zip(accelerations, (tau, 2 * tau, tau)):
        action += (velocity**2 / 2 + b * position) * dt
        action += b * velocity * dt**2 + b**2 * dt**3 / 3
        position += velocity * dt + b * dt**2 / 2
        velocity += b * dt
    return position, velocity, action


def response(inputs, bias):
    c0, c1 = (u + 2 * bias * v for u, v in zip(
        inputs["linear_Hz_per_G"], inputs["quadratic_Hz_per_G2"]
    ))
    return (c1 + c0) / (c1 - c0)


def calculate():
    inputs = load("inputs.json")
    ref = load(inputs["baseline"])
    g = ref["earth_nominal_acceleration_m_per_s2"]
    tau = inputs["tau_s"]
    phase_scale = 2 * math.pi * ref["mass_Rb87_kg"] / ref["h_J_s"] * tau**3
    d1, e1 = inputs["d1_image"]
    p, ep = inputs["phase_equivalent"]
    d2, _ = inputs["d2_image_design"]
    def scalar(d):
        return d * (2 * g + d)
    rho1 = response(inputs, inputs["B_high_G"])
    rho2 = response(inputs, inputs["B_second_design_G"])
    def estimate(d, fitted):
        return scalar(fitted) / d
    def other(d, fitted, measured):
        return measured * (estimate(d, fitted) + rho1 * (measured-d))
    s1 = estimate(d1, p)
    values = [other(*row) for row in itertools.product(
        interval(inputs["d1_image"]), interval(inputs["phase_equivalent"]),
        interval(inputs["d2_image_design"])
    )]
    sums = [estimate(d, fitted) for d, fitted in itertools.product(
        interval(inputs["d1_image"]), interval(inputs["phase_equivalent"])
    )]
    c2 = other(d1, p, d2)
    for b0, b1 in [(g, g+d1), (-2.1, 3.4), (3.3, 1.5)]:
        for z, v in [(0, 0), (0.123, -0.31)]:
            a = arm((b1,b0,b1), tau, z, v)
            b = arm((b0,b1,b0), tau, z, v)
            assert abs(a[0] - b[0]) < 1e-14 and abs(a[1] - b[1]) < 1e-14
            assert math.isclose(a[2]-b[2], (b1*b1-b0*b0)*tau**3,
                                rel_tol=1e-8, abs_tol=4e-18)
    return {
        "phase_scale_radians_per_acceleration_squared":phase_scale,
        "chip_off_public_data":{
            "prediction_and_reconstructed_fit_C":[scalar(d1),scalar(p)],
            "nominal_phase_at_tau_radians":[phase_scale*scalar(d1),phase_scale*scalar(p)],
            "C_image_range":list(map(scalar,interval(inputs["d1_image"]))),
            "C_port_range":list(map(scalar,interval(inputs["phase_equivalent"]))),
            "fitted_acceleration_difference_in_quadrature_only_if_independent":(p-d1)/math.hypot(e1,ep),
            "total_acceleration_sum_from_both_fits":s1,
            "sum_range":[min(sums),max(sums)],
            "b0_b1_effective_central":[(s1-d1)/2,(s1+d1)/2]
        },
        "second_setting_design":{
            "bias_ratio":rho1, "C2_signed_central":c2,
            "C2_given_input_ranges":[min(values),max(values)],
            "phase_radians_signed":[phase_scale*c2,phase_scale*min(values),phase_scale*max(values)],
            "second_bias_ratio":rho2,
            "differential_offset_amplification_per_equal_anchor_error":2/abs(rho1-rho2)
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = calculate()
    path = HERE / "results.json"
    if args.check:
        assert out == load("results.json")
        print("3724 primary OK")
    else:
        path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
