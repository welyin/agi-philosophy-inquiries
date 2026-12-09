"""One-carrier phase data and an energy-positive family of group-delay controls."""
import argparse
import json
import math
from pathlib import Path


def results():
    frequency = 88e6
    omega = 2 * math.pi * frequency
    d, dd = 31.6e-6, .1e-6
    angle = math.radians(1710)
    split = angle / d
    ds = split / omega
    # The following two values are engineering choices; only ds comes from the data.
    mean_s, eta = 1 / 100., .02
    s = [mean_s + ds / 2, mean_s - ds / 2]
    relative_moduli = [(mean_s / value) ** 2 for value in s]
    def delta_modulus(x):
        return eta * (x*x/(x*x-.25) + 4*x*x/(x*x-4))
    assert delta_modulus(0.) == delta_modulus(1.) == 0.
    derivative = -40*eta/9
    eps = 1e-6
    assert abs((delta_modulus(1+eps)-delta_modulus(1-eps))/(2*eps)-derivative) < 1e-9
    changes = [-s0*derivative/(2*k) for s0,k in zip(s,relative_moduli)]
    checks = {}
    for x in (.99, 1., 1.01):
        mod = delta_modulus(x)
        # Illustrative local constant phase moduli; compare the two routings at this x.
        phase = [mean_s / math.sqrt(k+mod) for k in relative_moduli]
        checks[str(x)] = d*omega*x*((phase[0]-phase[1])-ds)
    return {
        "source": "10.1103/PhysRevB.87.024502",
        "measured_inputs": {"carrier_Hz": frequency, "one_way_cavity_m": d,
                            "length_width_m": dd, "largest_reconstructed_rotation_deg": 1710},
        "absolute_circular_wavenumber_difference_rad_m": split,
        "wavenumber_difference_length_only_range": [angle/(d+dd), angle/(d-dd)],
        "absolute_circular_phase_slowness_difference_s_m": ds,
        "round_trip_phase_delay_difference_s": 2*angle/omega,
        "phase_turns_difference_round_trip": angle/math.pi,
        "illustrative_equal_static_and_carrier_port": {
            "selected_phase_speed_harmonic_mean_m_s": 1/mean_s,
            "spectator_frequencies_in_carrier_units": [.5, 2],
            "spectator_weights_in_reference_modulus": [eta, 4*eta],
            "carrier_speeds_m_s": [1/s0 for s0 in s],
            "added_modulus_at_zero_and_carrier": [0., 0.],
            "added_derivative_vs_normalized_frequency": derivative,
            "added_round_trip_group_delays_s": [2*d*value for value in changes],
            "change_in_differential_round_trip_group_delay_s": 2*d*(changes[0]-changes[1]),
            "incremental_rotation_rad_vs_flat_local_carrier_baseline": checks}}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [tidy(v) for v in obj]
    if isinstance(obj, float):
        return float(f"{obj:.11g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = tidy(results())
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("3552 independent results mismatch")
        print("3552 independent OK")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
