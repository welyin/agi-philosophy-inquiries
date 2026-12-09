"""Static interaction, Ramsey contrast and switching work on the same cubic oscillator lattice."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run(data):
    size = data["cells"]
    k = 2 * np.pi * np.fft.fftfreq(size)
    lap = 4 * np.sin(k / 2)**2
    lam = lap[:, None, None] + lap[None, :, None] + lap[None, None, :]
    active = lam > 0
    green_spectrum = np.zeros_like(lam)
    green_spectrum[active] = 1 / lam[active]
    green = np.fft.ifftn(green_spectrum).real
    bank = data["bank_separation"]

    def pair_kernel(distance):
        # Both positive ends are paired with their own translated opposite bank.
        return 2 * (green[distance, 0, 0] - green[distance, bank, 0])

    near, far = data["calibration_separations"]
    calibration = pair_kernel(near) - pair_kernel(far)
    coupling = -data["static_difference"] / calibration  # q^2/K
    index = data["measured_axial_mode_index"]
    speed = data["measured_axial_frequency"] / math.sqrt(lap[index])
    assert coupling > 0 and speed > 0
    rel_error = data["static_absolute_error"] / abs(data["static_difference"])
    frequency = speed * np.sqrt(lam[active])
    filtered_modes = np.sinc(frequency * data["ramp_width"] / (2 * np.pi))**2
    records = []
    for distance in data["transfer_distances"]:
        shape = 4 * np.sin(k * distance / 2)**2
        weight = np.broadcast_to(shape[:, None, None], lam.shape)[active]
        # <vac_1 | vac_0> in the finite nonzero-mode space.
        log_static_overlap = coupling * np.sum(weight / lam[active]**1.5) / (4 * speed * size**3)
        for dwell in data["dwell_times"]:
            phase = 2 * np.sin(frequency * dwell / 2)**2 * filtered_modes
            exponent = coupling * np.sum(weight * phase / lam[active]**1.5) / (2 * speed * size**3)
            # Symmetric branch forces +/- delta J/2, switch returns to zero.
            work = coupling * np.sum(weight * phase / lam[active]) / (4 * size**3)
            visibility = math.exp(-exponent)
            records.append({
                "distance": distance, "dwell": dwell, "ramsey_visibility": visibility,
                "range_from_static_calibration_only": [math.exp(-exponent * (1 + rel_error)),
                                                      math.exp(-exponent * (1 - rel_error))],
                "per_branch_mean_work": float(work),
                "adiabatic_field_overlap": math.exp(-log_static_overlap),
                "bell_pair_fidelity_phase_corrected": (1 + visibility) / 2,
            })
    ratio = coupling / (4 * math.pi**2 * speed)
    # Numerical log-band slopes from one decade of long wavelengths.
    low = np.geomspace(1e-6, 1e-5, 801)
    log_band = np.log(low)
    dipole = 2 * (1 - np.sinc(data["transfer_distances"][0] * low / np.pi))
    def integrate_log(values):
        return float(np.sum((values[:-1] + values[1:]) * np.diff(log_band) / 2))
    assert abs(integrate_log(np.ones_like(low)) / math.log(10) - 1) < 1e-12
    assert integrate_log(dipole) < 1e-8
    hold = data["static_holdout_separation"]
    return {
        "strength_q_squared_over_K": float(coupling), "wave_speed": speed,
        "potential_A_for_single_equal_ends": float(coupling / (4 * math.pi)),
        "uncompensated_zero_temperature_ramsey_log_time_coefficient": float(ratio),
        "uncompensated_log_size_coefficient_for_ground_overlap": float(ratio / 2),
        "neutral_log_band_weight_relative_to_uncompensated": integrate_log(dipole) / math.log(10),
        "expected_clock_conditional_angular_frequency_at_holdout": float(-coupling * pair_kernel(hold)),
        "predictions": records,
    }

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
