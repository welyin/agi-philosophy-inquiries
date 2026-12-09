"""Finite-NA recoil coverage and a two-arm scattered-photon fluctuation test."""

import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def angular_moments(low, high):
    # Azimuth has been integrated out. Entries in increasing powers of cos(theta).
    polynomials = {
        "probability": [1, 0, 1],
        "x2": [0.25, 0, 0.5, 0, -0.75],
        "y2": [0.75, 0, -0.5, 0, -0.25],
        "z2": [1, -2, 2, -2, 1],
    }
    return {label: 3/8 * sum(a*(high**(i+1)-low**(i+1))/(i+1)
                             for i,a in enumerate(polynomial))
            for label,polynomial in polynomials.items()}


def coefficients(signal_mean, port, background, fano):
    # For gamma-Poisson counts, cumulants of the latent intensity are
    # mean, mean*a, 2*mean*a^2, 6*mean*a^3 with a=F-1.
    a = fano-1
    k2, k3, k4 = signal_mean*a, 2*signal_mean*a*a, 6*signal_mean*a**3
    covariance = port**2*k2
    marginal_var = port*signal_mean+background+covariance
    mixed_22 = port**2*k2 + 2*port**3*k3 + port**4*k4
    # D=(X1-X2)(Y1-Y2)/2 from two independent gates.
    var_difference_estimator = mixed_22/2 + marginal_var**2 + covariance**2
    return covariance, var_difference_estimator


def calculate(inp):
    old = json.loads((BASE/inp["old_fit"]).read_text(encoding="utf-8"))
    thresholds = old["count_fluctuations"]["weighted_F_lower_bound_0_1_2_boxes"]
    setup = inp["prospective_two_cap_counters"]
    edge = math.sqrt(1-setup["NA_vacuum"]**2)
    forward, backward, allsky = (angular_moments(edge,1), angular_moments(-1,-edge),
                                angular_moments(-1,1))
    missing = angular_moments(-edge,edge)
    for axis,expected in zip(["probability","x2","y2","z2"], [1,0.2,0.4,1.4]):
        assert abs(allsky[axis]-expected)<1e-12
        assert abs(forward[axis]+backward[axis]+missing[axis]-expected)<1e-12
    eta = setup["quantum_efficiency_each_cap"]
    port = eta*forward["probability"]
    brightness = setup["scattered_photons_per_independent_gate"]
    bg = setup["independent_Poisson_background_per_arm_per_gate"]
    p = setup["false_positive_and_negative_upper_each"]
    null_var = coefficients(brightness,port,bg,1)[1]
    detection = []
    for fano in thresholds[:2]:
        signal, alternative_var = coefficients(brightness,port,bg,fano)
        # Halfway threshold; one-sided Cantelli controls both tails.
        n = math.ceil((1-p)/p * max(null_var, alternative_var)/(signal/2)**2)
        detection.append({
            "scattered_F_in_hypothesis": fano, "covariance_counts_squared": signal,
            "single_signal_port_F": 1+port*(fano-1),
            "false_covariance_budget_at_half_signal": signal/2,
            "sufficient_independent_gate_pairs": n,
            "alternative_pair_stat_variance": alternative_var,
        })
    # A beam splitter on the backward port avoids reliance on separating
    # forward-scattered light from the trapping beam. Both ports get half.
    back_port = eta*backward["probability"]/2
    back_signal, back_var = coefficients(brightness,back_port,bg,thresholds[0])
    back_null_var = coefficients(brightness,back_port,bg,1)[1]
    back_pairs = math.ceil((1-p)/p*max(back_var,back_null_var)/(back_signal/2)**2)
    return {
        "solid_angle_weights": {"forward":forward,"backward":backward,"outside_caps":missing},
        "captured_fraction_of_IID_single_photon_squared_kick_xyz":
            [(forward[key]+backward[key])/allsky[key] for key in ("x2","y2","z2")],
        "single_detected_port_probability":port,
        "mean_raw_counts_per_port_per_example_gate":port*brightness+bg,
        "null_pair_stat_variance":null_var,
        "finite_example_gate_tests":detection,
        "backward_only_equal_split_central_F": {
            "per_detector_probability":back_port, "covariance_counts_squared":back_signal,
            "sufficient_independent_gate_pairs":back_pairs},
        "two_box_mechanical_F_lower_bound":thresholds[2],
        "outside_caps_opposite_vs_same_y_pair_kick_variances_hbark_squared":
            [0,4*missing["y2"]/missing["probability"]],
        "outside_caps_fraction_of_single_event_y_diffusion":missing["y2"]/allsky["y2"],
    }


def sig(v):
    if isinstance(v,dict):
        return {k:sig(x) for k,x in v.items()}
    if isinstance(v,list):
        return [sig(x) for x in v]
    return float(format(v,".12g")) if isinstance(v,float) else v


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = sig(calculate(json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8"))))
    target = BASE/"independent_results.json"
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3823 independent results differ")
        print("3823 independent check passed")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
