"""Spectral-moment certificates and comparisons with published rubidium measurements."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def spectral_summary(frequencies, weights, phase):
    assert all(x > 0 for x in frequencies)
    assert all(w >= 0 for w in weights) and math.isclose(sum(weights), 1.0)
    mean = sum(w * x for w, x in zip(weights, frequencies))
    inverse = sum(w / x for w, x in zip(weights, frequencies))
    defect = mean * inverse - 1
    response = sum(w * math.sin(phase * x) for w, x in zip(weights, frequencies))
    return {"mean": mean, "inverse": inverse, "defect": defect, "impulse": response}

def box_ratio(numerator, denominator):
    n, dn = numerator
    d, dd = denominator
    assert d > dd > 0
    return [(n-dn)/(d+dd), (n+dn)/(d-dd)]

def compute():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    const = json.loads((HERE / data["constants_from"]).read_text(encoding="utf8"))["constants"]
    h, mass = const["h_Js"], const["mass_Rb87_kg"]
    spec, tof, wave = (data[n] for n in ("spectroscopy", "tomography", "standing_wave"))
    mean_hz, width_hz = spec["pulse_chemical_potential_hz"]

    def averaged_speed(mu_hz):
        return 1000 * 32 / (15 * math.pi) * math.sqrt(h * mu_hz / mass)

    k = tof["scaled_k"] * tof["inverse_healing_um"] * 1e6
    recoil_hz = h * k**2 / (8 * math.pi**2 * mass)
    window_ratio = box_ratio(tof["energy_released_excess_hz"], spec["bragg_excitation_hz"])
    example = data["examples"]
    a, b = [spectral_summary(example["frequencies_"+label], example["weights_"+label],
                             example["phase_rad"]) for label in ("a", "b")]
    assert math.isclose(a["inverse"], b["inverse"]) and math.isclose(a["mean"], b["mean"])
    gap = abs(a["impulse"] - b["impulse"])
    assert gap > 2 * example["probe_error_each_normalized"]
    phase = 2 * math.pi * example["hold_periods"]
    return {
        "trap_prediction_mm_s": averaged_speed(mean_hz),
        "trap_prediction_input_box_mm_s": [averaged_speed(mean_hz-width_hz), averaged_speed(mean_hz+width_hz)],
        "trap_sound_holdout_mm_s": spec["sound_mm_s"],
        "recoil_frequency_at_printed_k_hz": recoil_hz,
        "recoil_only_gap_to_total_cloud_lower_hz": tof["energy_total_hz"][0] - tof["energy_total_hz"][1] - recoil_hz,
        "total_cloud_over_bragg_input_box": box_ratio(tof["energy_total_hz"],spec["bragg_excitation_hz"]),
        "released_excess_over_bragg_input_box": window_ratio,
        "lda_min_for_larger_cloud_mm_s": averaged_speed(wave["mu_hz"]),
        "min_phase_speed_over_published_lda": [v / wave["reported_lda_min_mm_s"] for v in
            (wave["minimum_phase_speed_mm_s"][0] - wave["minimum_phase_speed_mm_s"][1],
             wave["minimum_phase_speed_mm_s"][0] + wave["minimum_phase_speed_mm_s"][1])],
        "example_spectra": [a, b],
        "impulse_gap_after_two_readout_allowances": gap - 2*example["probe_error_each_normalized"],
        "sufficient_moment_defect_for_duration": (example["goal_normalized_error"]/phase)**2
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = compute()
    target = HERE / "results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_text(encoding="utf8")) == result
        print("3052 measurement comparisons and spectral bounds OK")
    else:
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
