"""Reproduce timing-witness bounds for the matched 142Pm daughter records."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def matched_counts(omega, count):
    # Kienle et al., Sec. 4.1: 29 timestamps below zero, 14 above 2.70 s.
    width = 2.70
    bad_fraction = 43 / count
    centre = omega * width / 2
    assert centre < math.pi
    projected = (1 - bad_fraction) * math.cos(centre) - bad_fraction
    return {"matched_count_example": count, "phase_correction_rad": centre,
            "mean_cos_lower": projected}


def central_interval(omega, fraction):
    # A sharper bound for the separately reported central-set support and mean.
    lo, hi, mean = -.46, 2.70, .669
    assert omega * (hi - lo) <= math.pi / 2
    right = (mean - lo) / (hi - lo)
    phasor = (1 - right) * cmath.exp(1j * omega * lo) + right * cmath.exp(1j * omega * hi)
    phase = cmath.phase(phasor)
    for j in range(401):
        t = j / 400
        delta = (1 - t) * lo + t * hi
        chord = (1 - t) * math.cos(omega * lo - phase) + t * math.cos(omega * hi - phase)
        assert math.cos(omega * delta - phase) >= chord - 1e-13
    bad_delta = (math.pi + phase) / omega
    assert bad_delta > hi
    least = fraction * abs(phasor) - (1 - fraction)
    example = fraction * phasor + (1 - fraction) * cmath.exp(1j * omega * bad_delta)
    assert math.isclose(abs(example), least)
    return {"fraction": fraction, "test_phase_rad": phase, "central_strength": abs(phasor),
            "all_pairs_lower": least, "two_endpoint_upper_weight": right}


def paired_vs_shuffled(omega):
    # Controlled timestamps, not the data: the same four records on each device.
    # Events half a calibration period apart fit within a single monitoring cycle.
    delta = .669
    times_r = [10, 10 + math.pi / omega, 30, 30 + math.pi / omega]
    times_p = [t + delta for t in times_r]
    right = sum(math.cos(omega * (p - r - delta)) for r, p in zip(times_r, times_p)) / 4
    switched = [times_p[i] for i in (1, 0, 3, 2)]
    wrong = sum(math.cos(omega * (p - r - delta)) for r, p in zip(times_r, switched)) / 4
    assert sorted(switched) == times_p and math.isclose(right, 1) and math.isclose(wrong, -1)
    return {"true_pair": right, "same_single_detector_records_wrong_pair": wrong,
            "independent_injection_sign_cross_mean": sum(a*b for a in (-1, 1) for b in (-1, 1)) / 4}


def invisible_species():
    # Rows are daughter states, columns orthogonal neutrino-mass alternatives.
    eta = .6
    daughters = ((1, 0), (eta, math.sqrt(1 - eta**2)))
    reference = [[sum(u[i] * u[j] for u in daughters) / 2 for j in range(2)] for i in range(2)]
    joint_read = []
    for relative in (1, -1):
        psi = [[daughters[k][i] * (relative if k else 1) / math.sqrt(2)
                for k in range(2)] for i in range(2)]
        for i in range(2):
            for j in range(2):
                assert math.isclose(sum(psi[i][k] * psi[j][k] for k in range(2)), reference[i][j])
        joint_read.append((sum(psi[0]) / math.sqrt(2)) ** 2)
    return {"daughter_density_all_preparations": reference,
            "controlled_joint_projection_plus_or_minus": joint_read,
            "controlled_joint_projection_dephased": (1 + eta**2) / 4}


def canonical(obj):
    if isinstance(obj, float):
        return round(obj, 12)
    if isinstance(obj, list):
        return [canonical(item) for item in obj]
    if isinstance(obj, dict):
        return {key: canonical(value) for key, value in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    omega = .884 / 2
    result = {"2010_2013_matched_two_detectors": {
        "omega_probe_rad_per_second": omega,
        "within_window_from_tail_counts": [matched_counts(omega, n) for n in (2800, 2940)],
        "central_window_with_mean": [central_interval(omega, f) for f in (.98, .99)],
        "table1_two_fit_phase_diff_rad": 2.55 - 1.98,
        "mean_delay_times_reference_omega_rad": .669 * .884,
        "illustrative_pairing": paired_vs_shuffled(omega)},
        "2014_2019_separate_run": {"manual_automatic_events": [9001, 8839],
        "two_experiment_modulation_amplitude_difference": .23 - .019,
        "difference_over_quadrature_printed_errors": (.23 - .019) / math.hypot(.04, .015)},
        "unobserved_neutrino_example_not_measured": invisible_species()}
    record = json.dumps(canonical(result), indent=2, sort_keys=True) + "\n"
    dest = Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_text(encoding="utf-8") != record:
            raise ValueError("Independent result changed")
    else:
        dest.write_text(record, encoding="utf-8")
    print("2218 independent", hashlib.sha256(record.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
