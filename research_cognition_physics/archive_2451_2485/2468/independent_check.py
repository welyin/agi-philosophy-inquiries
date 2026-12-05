"""Conditional spin identity and independently calibrated small-signal charge dynamics."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rounded(x):
    return round(x, 10)


def records(total, samples):
    step = total / samples
    same = (1 + math.exp(-2 * step)) / 2
    accepted = same ** samples
    nojump = math.exp(-total)
    retained = nojump / accepted
    assert abs(retained - math.cosh(step) ** (-samples)) < 1e-12
    assert accepted + 1e-12 >= nojump
    # Directly sum over even positive jump counts per sample interval.
    even = sum(math.exp(-step) * step ** n / math.factorial(n) for n in range(0,64,2))
    assert abs(even ** samples - accepted) < 1e-12
    return {"samples":samples, "all_occupied_on_initially_loaded_trials":rounded(accepted),
            "return_without_jump_given_all_occupied":rounded(retained),
            "Bell_given_all_occupied_fresh_lead":rounded((1+3*retained)/4),
            "joint_Bell_and_all_occupied_fresh_lead":rounded((accepted+3*nojump)/4)}


def run():
    heater_Hz = 48.7
    charge_Hz = 2*heater_Hz
    boundary = math.acosh(3.)
    lag = math.atan(math.pi / boundary)
    phase_rows = []
    for deg in (60.,45.,30.):
        kt = math.pi / math.tan(math.radians(deg))
        phase_rows.append({"calibrated_max_lag_deg":deg,"min_kt_over_cycle":rounded(kt),
                           "min_rate_per_s":rounded(kt*charge_Hz),
                           "max_conditional_Bell":rounded((1+3/math.cosh(kt))/4)})
    return {"reported_heater_Hz":heater_Hz,"second_harmonic_Hz":charge_Hz,
            "period_ms":rounded(1000/charge_Hz),
            "fresh_lead_separability_after_one_cycle":{"kt":rounded(boundary),
                   "rate_per_s":rounded(boundary*charge_Hz),"intrinsic_lag_deg":rounded(math.degrees(lag)),
                   "min_charge_amplitude_fraction_of_static_slope":rounded(math.cos(lag))},
            "conditional_forecasts_not_published_observations":phase_rows,
            "finite_observer_at_kt_2":[records(2.,m) for m in (1,4,16,64)],
            "Hofmann_separate_dot_Fig3a":{
                "published_weights_out_ground_in_ground_in_excited":[76.7,78.5,75.4],
                "saturated_pair_conditional_excited_weight":rounded(75.4/(78.5+75.4)),
                "relative_weight_difference_over_mean":rounded((78.5-75.4)/((78.5+75.4)/2))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    output = (json.dumps(result, indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == result
    else:
        path.write_bytes(output)
    print(hashlib.sha256(output).hexdigest()[:12])
