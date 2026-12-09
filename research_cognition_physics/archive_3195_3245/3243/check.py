"""Round 3243. Frequency/linewidth f = angular frequency/(2 pi)."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANCK = 6.62607015e-34


def raw_receipt(entry, data):
    assert len(data) == entry["bytes"] and not any(data)
    assert hashlib.md5(data).hexdigest() == entry["md5"]
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]


def compute(data):
    freq = data["frequencies_mhz"]
    cal = data["power_calibration_methods"]
    mode_hz = freq["resonator"] * 1e6
    linewidth_hz = mode_hz / cal["loaded_Q"]
    kappa = math.tau * linewidth_hz
    efficiency = cal["loaded_Q"] / cal["simulated_coupling_Q"]
    predicted = freq["initial_pull"] * freq["heldout_clock"] / freq["clock_calibration"]
    comparison = predicted - freq["reported_heldout_pull_approximate"]
    powers = {"printed_watts": cal["printed_example_watts"],
              "printed_dbm": 1e-3 * 10 ** (cal["printed_example_dbm"] / 10)}
    outputs = {}
    for label, power in powers.items():
        incident_rate = power / (PLANCK * mode_hz)
        n = 4 * efficiency * incident_rate / kappa
        readouts = []
        for pull_mhz in [freq["initial_pull"], predicted]:
            ratio = pull_mhz * 1e6 / linewidth_hz
            # Single calibrated coupling port to a passive cavity; other losses still dephase.
            amplitudes = [1 - 2 * efficiency / (1 + sign * 1j * ratio) for sign in [1, -1]]
            assert abs(abs(amplitudes[0]) - abs(amplitudes[1])) < 1e-15
            separation = abs(amplitudes[0] - amplitudes[1])
            rate = incident_rate * separation ** 2
            cavity_distance_sq = 4 * n * ratio ** 2 / (1 + ratio ** 2) ** 2
            gamma = kappa * cavity_distance_sq / 2
            assert math.isclose(rate, 2 * efficiency * gamma, rel_tol=1e-13)
            readouts.append({"chi_mhz": pull_mhz, "reflection_amplitude_separation": separation,
                             "steady_dephasing_per_s": gamma,
                             "external_difference_photons_per_s": rate,
                             "external_difference_power_w": PLANCK * mode_hz * rate,
                             "direct_power_imbalance_w": 0.0})
        outputs[label] = {"W": power, "n": n, "drive_mhz": math.sqrt(n) * linewidth_hz / 2e6,
                          "matched_pure_dispersive_control": readouts,
                          "dephasing_ratio": readouts[1]["steady_dephasing_per_s"] /
                                             readouts[0]["steady_dephasing_per_s"]}
    loc = {}
    for label, width in [("main_approx", freq["main_text_approximate_linewidth"]),
                         ("methods_Q", linewidth_hz / 1e6)]:
        a = width / 2
        # Compare the extrema with the two analytic roots by central finite differences.
        def peak(detuning, power):
            return detuning / (detuning ** 2 + a ** 2) ** power
        for degree in (1, 2):
            extremum = a / math.sqrt(2 * degree - 1)
            assert all(peak(extremum, degree) > peak(extremum + direction * a/100, degree)
                       for direction in [-1, 1])
        loc[label] = {"odd_phase_peak_abs_detuning_mhz": a,
                      "odd_log_contrast_rate_peak_abs_detuning_mhz": a / math.sqrt(3)}
    for entry in data["public_files"]:
        raw_receipt(entry, bytes(entry["bytes"]))
    return {"round": 3243, "heldout_chi_mhz": predicted,
            "difference_to_rounded_holdout_mhz": comparison, "coupling_port_fraction_model": efficiency,
            "power_calibrations": outputs, "odd_lineshape_predictions": loc,
            "source_bytes_verified_against_null_pattern": [x["id"] for x in data["public_files"]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--raw-dir", type=Path, help="optional directory with author-supplied MAT files")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    if args.raw_dir is not None:
        for entry in data["public_files"]:
            raw_receipt(entry, (args.raw_dir / entry["file"]).read_bytes())
    result = compute(data)
    # Stabilize stored decimals across math libraries; assertions above use unrounded values.
    def decimals(x):
        if isinstance(x, float):
            return float(format(x, ".12g"))
        if isinstance(x, list):
            return [decimals(y) for y in x]
        if isinstance(x, dict):
            return {k: decimals(v) for k, v in x.items()}
        return x
    result = decimals(result)
    path = HERE / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
        print("3243 OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
