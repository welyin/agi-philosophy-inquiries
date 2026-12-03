"""All-herald CH test for the heat-selected source and dual-rail clock."""
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np


RESULTS = Path(__file__).with_name("independent_results.json")
I = np.eye(2)


def num(value):
    return float(f"{float(value):.11g}")


def left_partial(rho):
    return np.trace(rho.reshape(2,2,2,2), axis1=1, axis2=3)


def project(vec):
    return np.outer(vec,vec.conj())


def four_events(rho, ua, ub, ratio, eta):
    # No click maps to zero. Return joint plus at 01,10,11, then OR at 00.
    c, s = np.sqrt([ratio/(1+ratio),1/(1+ratio)])
    a = [eta*project(ua @ [0,1]), eta*project(ua @ [c,s])]
    b = [eta*project(ub @ [0,1]), eta*project(ub @ [-c,s])]
    E = [np.kron(a[0],b[1]), np.kron(a[1],b[0]), np.kron(a[1],b[1]),
         np.kron(a[0],I)+np.kron(I,b[0])-np.kron(a[0],b[0])]
    return np.array([np.trace(m @ rho).real for m in E])


def ch(events):
    return events[0]+events[1]-events[2]-events[3]


def run():
    # Rows: source u,v. Columns: clock h0,h2 (orthonormal for chi=pi).
    m = np.array([[1,2],[1,-1]])/math.sqrt(7)
    rho = project(m.ravel())
    classical = sum(project((m @ np.diag(np.eye(2)[a])).ravel()) for a in range(2))
    assert np.allclose(left_partial(rho),left_partial(classical))
    assert np.min(np.linalg.eigvalsh(classical.reshape(2,2,2,2).swapaxes(1,3).reshape(4,4))) > -1e-13
    ua, vals, vt = np.linalg.svd(m)
    ub = vt.T
    initial_ratio = vals[1]/vals[0]
    k = .25
    filter_s = ua @ np.diag([1,k/initial_ratio]) @ ua.T
    lift = np.kron(filter_s,I)
    filtered = lift @ rho @ lift.T
    class_f = lift @ classical @ lift.T
    f_rate = np.trace(filtered)
    assert abs(np.trace(class_f)-f_rate)<1e-14
    assert abs(f_rate-17*(7+math.sqrt(13))/224)<1e-14
    assert np.allclose((ua.T @ filter_s @ m @ ub)/math.sqrt(f_rate),
                       np.diag([1,k])/math.sqrt(1+k*k))
    eta = .8
    events = four_events(filtered/f_rate,ua,ub,k,eta)
    # The 11 amplitude cancels exactly in the stated Schmidt frame.
    assert abs(events[2]) < 1e-14
    events[2] = 0.0
    j = ch(events)
    j_class = ch(four_events(class_f/f_rate,ua,ub,k,eta))
    assert abs(j-8/2125)<1e-14 and j_class<=0
    j_white = ch(four_events(np.eye(4)/4,ua,ub,k,eta))
    assert abs(j_white+.48)<1e-14

    local_max = -100
    for a0,a1,b0,b1 in itertools.product((0,1),repeat=4):
        score = a0*b1 + a1*b0 - a1*b1 - (a0 or b0)
        local_max = max(local_max,score)
    assert local_max == 0
    win, lose = sum(events[:2])/4, sum(events[2:])/4
    assert abs(win-32/2125)<1e-14 and abs(lose-30/2125)<1e-14
    fixed_bet = F(1,31)
    log_gain = win*math.log1p(fixed_bet) + lose*math.log1p(-fixed_bet)
    original_heat = F(7,324)
    flag = float(original_heat)*f_rate
    tsirelson = (math.sqrt(2)-1)/2
    return {"source_clock_phase": "pi, post-heat, predicted; no empirical data",
            "pre_filter_state_schmidt_amplitude_ratio": num(initial_ratio),
            "unfiltered_efficiency_threshold_for_listed_CH_settings": num(2*(1+initial_ratio)/(3+initial_ratio)),
            "pre_filter_positive_heat_per_original_ready": num(original_heat),
            "pre_setting_local_filter_success_given_heat": num(f_rate),
            "accepted_early_flags_per_original_ready":num(flag),
            "postfilter_schmidt_ratio": k, "min_symmetric_efficiency_strict":num(F(10,13)),
            "efficiency_example":eta, "event_probabilities_01_10_11_00_OR":list(map(num,events)),
            "observed_CH_predicted_on_all_early_flags":num(j), "CH_per_original_ready":num(flag*j),
            "classical_orthogonal_clock_history_CH_with_same_local_filter":num(j_class),
            "deterministic_local_CH_max":local_max, "white_noise_strict_upper":num(j/(j-j_white)),
            "one_probability_error_each_of_four_strict_upper":num(j/4),
            "erroneous_early_heat_quantum_flag_upper_for_true_violation_at_central_J":num(j/tsirelson),
            "anytime_valid_fixed_bet":str(fixed_bet), "positive_score_probability":num(win),
            "negative_score_probability":num(lose),"model_expected_log_gain_per_early_flag":num(log_gain),
            "early_flags_for_mean_log_to_reach_log20":num(math.log(20)/log_gain),
            "original_ready_for_mean_log_to_reach_log20":num(math.log(20)/log_gain/flag),
            "fixed_qubit_controls": "local pre-registered Schmidt bases, herald before random settings; count all no-clicks"}


if __name__ == "__main__":
    data = (json.dumps(run(), indent=2) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        assert RESULTS.read_bytes() == data
    elif sys.argv[1:]:
        raise SystemExit("Usage: independent_check.py [--check]")
    else:
        with RESULTS.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
