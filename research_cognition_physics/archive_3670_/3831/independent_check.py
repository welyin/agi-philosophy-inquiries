"""Audit a SWAP witness and a fixed-time two-rate echo discrimination."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]],complex)
Z = np.diag([1,-1])
I = np.eye(2)


def evolve(tx, tz):
    radius = math.hypot(tx,tz)
    return (math.cos(radius)*I-1j*np.sinc(radius/math.pi)*(tx*X+tz*Z))


def echo_parity(g, detuning_half, hz, time_s, pulse_only, calibration_rate):
    half = 0.5/hz
    psi = np.array([1,0],complex)
    sign = 1
    for _ in range(round(hz*time_s)):
        psi = evolve(0 if pulse_only else g*half,sign*detuning_half*half)@psi
        if pulse_only:
            psi = evolve(g/calibration_rate,0)@psi
        sign *= -1
        psi = evolve(0 if pulse_only else g*half,sign*detuning_half*half)@psi
    assert math.isclose(np.vdot(psi,psi).real,1,rel_tol=1e-12)
    return -np.vdot(psi,Y@psi).real


def calculate(data):
    src, new = data["same_two_Sr88_ions"],data["prospective_holdout"]
    time_s = src["interaction_time_s"]
    original = src["echoes_per_second"]
    future = new["echoes_per_second"]
    pulse = src["collective_pi_pulse_max_s"]
    w, dw = src["swap_raw_and_error"]
    angle_rows = []
    for k in range(3):
        angle = math.asin(max(0,-w-k*dw))/2
        angle_rows.append({
            "error_bar_multiplier":k, "nonlocal_action_rad_lower":angle,
            "mean_nonlocal_rate_mHz_cycles_lower":angle/(2*math.pi*time_s)*1e3,
            "mean_rate_Hz_if_all_from_30_pulses_lower":angle/(2*math.pi*time_s*original*pulse),
            "per_collective_pulse_nonlocal_angle_rad_lower":angle/(time_s*original),
        })
    mean, error = src["phase_scan_xi_over_2pi_mHz_and_error"]
    gs = [4*math.pi*1e-3*x for x in [mean-error,mean,mean+error]]
    d = math.pi*src["nominal_relative_detuning_Hz"]
    alpha = src["reduction_factor_for_phase_scan"]
    raw = []
    for rate in (original,future):
        pair = [echo_parity(gs[1],d,rate,time_s,b,original) for b in [False,True]]
        raw.append({"rate_Hz":rate,"intrinsic_continuous_pulse":pair,
                    "example_if_both_contrasts_0p75":[alpha*x for x in pair]})
    alpha_min,alpha_max = new["new_independent_detection_contrast_interval"]
    boxes = {}
    for model, factor in (("continuous",1), ("pulse_only",future/original)):
        # Accumulated rotation in the interaction picture of the toggled gradient.
        area = gs[-1]*time_s*factor
        delta_echo = 4*area*math.sin(d/(2*future))
        # Replacing the free propagation over all pulse windows by the
        # registered toggling-control model costs at most two norm terms.
        delta_finite = 4*(2*gs[-1]+d)*future*time_s*pulse
        lo = alpha_min*(math.sin(2*gs[0]*time_s*factor)-delta_echo-delta_finite)
        hi = alpha_max*(math.sin(2*gs[-1]*time_s*factor)+delta_echo+delta_finite)
        boxes[model] = {"bounded_raw_parity_interval":[lo,hi],
                        "intrinsic_residual_gradient_allowance":delta_echo,
                        "intrinsic_finite_width_allowance":delta_finite}
    sep = boxes["pulse_only"]["bounded_raw_parity_interval"][0]-boxes["continuous"]["bounded_raw_parity_interval"][1]
    eps = new["absolute_readout_halfwidth"]
    prob = new["failure_probability"]
    assert sep>2*eps
    assert math.isclose(echo_parity(0,d,future,time_s,False,original),0,abs_tol=1e-12)
    return {
        "model_independent_action_from_raw_witness":angle_rows,
        "pulse_model_extra_area_per_echo_central_rad":gs[1]/original,
        "pulse_model_extra_rate_Hz_if_concentrated_in_10us":gs[1]/(2*math.pi*original*pulse),
        "example_exact_toggling_results":raw,
        "four_Hz_cross_rate_envelopes":boxes,
        "remaining_gap_after_readout_halfwidth_on_both_sides":sep-2*eps,
        "independent_signed_parity_shots_for_chosen_halfwidth_Hoeffding":math.ceil(2*math.log(2/prob)/eps**2),
        "direct_singlet_fraction_lower_central_one_two_bars":[(1-w-k*dw)/2 for k in range(3)],
    }


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(format(v,".11g")) if isinstance(v,(float,np.floating)) else v


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=rounded(calculate(json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8"))))
    target=BASE/"independent_results.json"
    if args.check:
        if output!=json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3831 independent results differ")
        print("3831 independent check passed")
    else:
        target.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
