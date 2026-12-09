"""Cross-analyzer comparison in silicon and a signed, same-efficiency spin channel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def measurements():
    # Gentile et al., Phys. Rev. C 100, 034005 (2019), Eq. 17 and conclusion.
    norm, model, he_ratio = 0.0473, 0.76, 1.26
    mirror_fit, mirror_fit_width, flipping = 1.20, 0.18, 15
    efficiency = (flipping-1)/(flipping+1)
    he_amplitude = model*he_ratio
    moment = norm*he_amplitude
    ideal_angle = math.asin(moment)
    y = np.array([[0., -1j], [1j, 0.]])
    ident = np.eye(2)
    bell = np.eye(2).ravel()/math.sqrt(2)
    def bell_vector(angle):
        unitary = math.cos(angle/2)*ident-1j*math.sin(angle/2)*y
        np.testing.assert_allclose(unitary.conj().T@unitary, ident, atol=1e-14)
        return np.kron(unitary, ident)@bell
    def pure(v):
        return np.outer(v, v.conj())
    def signed_bell(angle):
        return pure(bell_vector(angle))-pure(bell_vector(-angle))
    signal_cases = []
    for angles in [[ideal_angle], [ideal_angle, math.pi-ideal_angle]]:
        signed = sum(signed_bell(a) for a in angles)/len(angles)
        distance = sum(abs(np.linalg.eigvalsh(signed)))/2
        fidelity = sum(abs(np.vdot(bell,bell_vector(a)))**2 for a in angles)/len(angles)
        np.testing.assert_allclose(distance, moment, atol=1e-14)
        signal_cases.append({"mirror_channel_Bell_trace_distance":distance,
                             "Bell_fidelity_to_unchanged":fidelity})
    sine_read = 2*norm*efficiency
    return {
        "he_normalized_S_from_reported_ratio":he_amplitude,
        "mirror_normalized_S_fit":mirror_fit,
        "mirror_calibrated_analyzer_product":efficiency,
        "rotator_period_mm":20., "opposed_readout_separation_mm":10.,
        "he_to_mirror_peak_to_peak": sine_read*he_amplitude,
        "mirror_fit_peak_to_peak":sine_read*mirror_fit,
        "mirror_fit_only_peak_to_peak_width":sine_read*mirror_fit_width,
        "conditional_mean_sine_small_angle":moment,
        "two_axis_distributions": signal_cases,
        "quoted_single_rotation_times_136":136*3.27e-4,
        "paper_ideal_total_used_in_fit":norm,
        "relative_difference_from_per_bounce_product":norm/(136*3.27e-4)-1
    }


def rounded(value):
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value, ".10g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    result = rounded(measurements())
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3133 independent OK")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
