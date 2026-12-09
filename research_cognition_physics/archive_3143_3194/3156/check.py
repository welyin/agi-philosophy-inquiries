"""Exact constant-force segments, mixed gravity/Zeeman response and null tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def trajectory(durations, accelerations):
    """Integrated classical action divided by inertial mass, including each potential."""
    position = velocity = action = 0.
    for h, f in zip(durations, accelerations):
        action += h * (velocity**2 / 2 + f * position) + f * velocity * h**2 + f**2 * h**3 / 3
        position += velocity * h + 0.5 * f * h**2
        velocity += f * h
    return position, velocity, action


def device(t, k, d, a, g, mass_over_hbar):
    u = t - d
    assert u > 0 and k > 0
    kick = a * u / k
    durations = [k, d, 2*u, d, k]
    top = trajectory(durations, [kick-g, -g, -g, -g, kick-g])
    ref = trajectory(durations, [-g, -g, a-g, -g, -g])
    np.testing.assert_allclose(top[:2], ref[:2], atol=1e-12)
    aa = u**2 * (t + 2*k + 2*d) / 3
    ag = -u * ((t + k/2)**2 + k**2 / 12 - u**2 / 3)
    phase = (top[2] - ref[2]) * mass_over_hbar
    np.testing.assert_allclose(phase, mass_over_hbar * (aa * a**2 + ag * a*g), atol=5e-12)
    return phase, top[0]


def rounded(x):
    return round(float(x), 9)


def calculate():
    p = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    mh = p["mass_Rb87_kg"] * math.tau / p["h_J_s"]
    ge = p["published_effective_acceleration_m_per_s2"]
    time = p["timing_us"]
    k = time["kick_width"] * 1e-6
    mechanical_d = time["delay_mechanical"] * 1e-6
    d = mechanical_d + time["holding_rise"] * 0.5e-6
    tmax = time["max_ballistic_duration"] * 0.5e-6
    polynomial = lambda t: (t-d) * (t*t+(k+d)*t+(k+d)**2)
    phase_full = device(tmax, k, d, ge, ge, mh)[0]
    np.testing.assert_allclose(-phase_full, mh * ge**2 * polynomial(tmax) / 3)
    halfstep = np.diff(p["four_point_times_half_duration_us"]) * 1e-6
    np.testing.assert_allclose(halfstep, halfstep[0])
    phases = [device(t*1e-6, k, d, ge, ge, mh)[0] for t in p["four_point_times_half_duration_us"]]
    third = np.diff(phases, n=3)[0]
    np.testing.assert_allclose(third, -2 * mh * ge**2 * halfstep[0]**3)
    rows = []
    delta = p["designed_symmetric_hold_change_fraction"] * ge
    for t_us in p["design_half_durations_us"]:
        t = t_us * 1e-6
        v0 = device(t, k, d, ge, ge, mh)
        plus, minus = (device(t, k, d, ge + sign * delta, ge, mh) for sign in (1, -1))
        z_half = (plus[1] - minus[1]) / 2
        even = (plus[0] + minus[0]) / 2 - v0[0]
        odd = (plus[0] - minus[0]) / 2
        np.testing.assert_allclose(even, mh * (t+2*k+2*d) * z_half**2 / (12 * (t+k)**2), atol=1e-11)
        rows.append({"T_half_us": t_us, "half_separation_recombined_centers_um": rounded(z_half*1e6),
                     "even_phase_rad": rounded(even), "odd_phase_rad": rounded(odd)})
    cur, err = p["imaging_levitation_current_mA"]
    full_separation = 0.5 * ge * ((tmax+k/2)**2 - (k+mechanical_d)**2)
    return {"round":3156, "comparison_at_2T_2p4ms": {
        "square_pulse_phase_magnitude_rad":rounded(abs(phase_full)),
        "phase_over_2pi_cycles":rounded(abs(phase_full)/math.tau),
        "instantaneous_limit_magnitude_rad_same_geff":rounded(mh * ge**2 * tmax**3 / 3),
        "square_pulse_if_second_order_magnetic_acceleration_omitted_rad":rounded(mh * p["earth_nominal_acceleration_m_per_s2"]**2 * polynomial(tmax) / 3),
        "authors_trajectory_estimate_midpoint_um":rounded(full_separation*1e6),
        "instantaneous_limit_phase_fraction_from_current_width":rounded((err/cur)**2)},
        "new_square_pulse_holdouts":rows,
        "odd_response_sign_reversal_half_duration_us":rounded((k+d)*(k+3*d)/k * 1e6),
        "third_difference_signed_phase_rad_for_listed_times":rounded(third),
        "finite_pulse_relative_sign":"ballistic minus reference, opposite the positive phase convention for Eq. 5"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    res = calculate()
    file = HERE / "results.json"
    if args.check:
        assert json.loads(file.read_text(encoding="utf-8")) == res
        print("3156 check OK")
    else:
        file.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

