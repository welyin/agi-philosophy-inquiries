"""Reproduce sign/order and conditional timing tolerances for the MUSTACHE audit."""

import argparse
import json
from math import isclose, sqrt
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent


def calculate(data):
    constants = data["numerical_constants"]
    hartree = constants["hartree_eV"]
    rest = constants["electron_rest_eV"]
    kinetic = data["electron_kinetic_eV"]
    momenta = {tag: sqrt(2 * energy / hartree) for tag, energy in kinetic.items()}
    ratio = momenta["Ar_2p"] / momenta["Ar_1s"]
    relativistic_ratio = ratio * sqrt((2 * rest + kinetic["Ar_2p"]) / (2 * rest + kinetic["Ar_1s"]))
    calibrator = data["same_instrument_N2_reference"]
    slope = calibrator["observed_shortening_ns_approx"] / calibrator["published_electron_momentum_au"]
    conditional_tof = {tag: -slope * momenta[tag] for tag in ("Ar_1s", "Ar_2p")}
    gap = conditional_tof["Ar_1s"] - conditional_tof["Ar_2p"]

    # If the directional gains on both gates are within epsilon of one common
    # positive gain, this is the exact drift at which their order can reverse.
    epsilon = (ratio - 1) / (ratio + 1)
    assert isclose((1 - epsilon) * ratio, 1 + epsilon)
    assert conditional_tof["Ar_2p"] < conditional_tof["Ar_1s"] < 0
    # At the witness bound their projected momenta agree exactly. Larger
    # relative losses of 2p acceptance break the frozen order.
    assert isclose((1 / ratio) * momenta["Ar_2p"], momenta["Ar_1s"])
    assert (1 / ratio - 0.01) * momenta["Ar_2p"] < momenta["Ar_1s"]
    observations = data["held_out_Ar_ion_observations"]
    assert observations["Ar_1s"]["shift"] == "negative"
    assert observations["Ar_2p"]["shift"] == "more negative than Ar_1s"
    assert observations["individual_Ar_peak_times_ns"] is None

    return {
        "round": data["round"],
        "nonrel_electron_momenta_au": {tag: round(p, 6) for tag, p in momenta.items()},
        "p2p_divided_by_p1s": round(ratio, 8),
        "p2p_divided_by_p1s_relativistic": round(relativistic_ratio, 8),
        "critical_gain2p_divided_by_gain1s_no_offset": round(1 / ratio, 8),
        "critical_two_sided_fractional_gain_drift_no_offset": round(epsilon, 8),
        "illustrative_transfer_from_N2": {
            "approx_ns_per_au": round(slope, 5),
            "conditional_Ar_shifts_ns": {tag: round(t, 3) for tag, t in conditional_tof.items()},
            "max_opposing_differential_timing_offset_before_order_reverses_ns": round(gap, 3),
            "max_uniform_per_gate_absolute_error_for_guaranteed_order_ns": round(gap / 2, 3)
        },
        "measured_Ar_order_agrees": True,
        "measured_Ar_numerical_ratio": None,
        "reason": "Published text gives the ordering but no independent peak-center table. The conditional times are predictions, not measurements."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((DIRECTORY / "independent_inputs.json").read_text(encoding="utf-8"))
    result = calculate(data)
    destination = DIRECTORY / "independent_results.json"
    if args.check:
        if json.loads(destination.read_text(encoding="utf-8")) != result:
            raise SystemExit("saved 3896 independent results differ")
        print("3896 MUSTACHE independent checks passed")
    else:
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
