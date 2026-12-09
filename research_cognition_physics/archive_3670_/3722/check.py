"""Stopped Raman heating and a replayed shutter, via the no-click birth-death chain."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent


def simulate(v, cap, steps):
    raw = json.loads((HERE / v["rb_scale"]).read_text(encoding="utf8"))["values"]
    f = raw["frequency_Hz"]
    hf = raw["h_Js"] * f
    nu = 1 / math.expm1(hf / (raw["kB_J_K"]*raw["initial_T_uK"]*1e-6))
    gamma = math.tau * raw["native_linewidth_Hz"]
    a = v["C"] * gamma / (2 * (1 + (f/raw["cavity_HWHM_Hz"])**2))
    eta, horizon = v["per_color_counter_efficiency"], v["deadline_s"]
    up = gamma * nu + a
    down = gamma * (nu + 1) + a
    unseen_up, unseen_down = up - eta*a, down - eta*a
    k = np.arange(cap+1, dtype=float)
    esc = up*(k+1) + down*k
    dt = horizon / steps
    # Four integrals after the number histogram: S, S^2, S*m, S*u.
    state = np.zeros(cap + 5)
    state[:cap+1] = (nu/(1+nu))**k / (1+nu)

    def derivative(t, y):
        p = y[:cap+1]
        dp = -esc*p
        dp[1:] += unseen_up*k[1:]*p[:-1]
        dp[:-1] += unseen_down*k[1:]*p[1:]
        survival = p.sum()
        open_mean = nu + a/gamma * (-math.expm1(-gamma*t))
        return np.r_[dp, survival, survival**2, k@p, survival*open_mean]

    for step in range(steps):
        t = step*dt
        s1 = derivative(t,state)
        s2 = derivative(t+dt/2,state+dt*s1/2)
        s3 = derivative(t+dt/2,state+dt*s2/2)
        s4 = derivative(t+dt,state+dt*s3)
        state += dt/6*(s1+2*s2+2*s3+s4)
    p = state[:cap+1]
    assert np.min(p) >= 0
    S = float(p.sum())
    exposure, survival2, selected, replayed = map(float,state[-4:])
    input_quanta = a*exposure
    bath_f = gamma*(selected-nu*exposure)
    bath_r = gamma*(replayed-nu*exposure)
    p_false_replay = (1-S**2)/2
    nu_max = nu+a/gamma
    # Conditional no-click mean is bounded by the always-on mean, itself <= nu_max.
    latency_bias = eta*a*(2*nu_max+1)*v["max_latency_s"]*(1-S)
    # Bootstrap not needed: two independent Bernoulli means, bounded bias per arm.
    gap = p_false_replay-latency_bias-2*v["probability_error_each_arm"]
    samples = math.ceil(2*math.log(40)/gap**2)
    bound_cross = horizon*(cap+1)*up*(nu_max/(1+nu_max))**cap
    first_down = nu/(1+nu)**2 * eta*a * (-math.expm1(-(2*up+down)*horizon))/(2*up+down)
    return {
        "initial_occupation": nu, "net_probe_quanta_per_second": a,
        "timeout_probability": S, "mean_exposure_ms": 1000*exposure,
        "optical_input_quanta_each_arm": input_quanta, "optical_input_J_each_arm": hf*input_quanta,
        "bath_out_quanta_at_gate_feedback": bath_f, "bath_out_quanta_at_gate_replay": bath_r,
        "terminal_n_feedback": nu+input_quanta-bath_f, "terminal_n_replay":nu+input_quanta-bath_r,
        "difference_n_after_delays":[(bath_r-bath_f)*math.exp(-gamma*t) for t in v["optional_post_gate_readout_delays_s"]],
        "first_detector_color_mean_feedback": eta*a*exposure,
        "first_detector_color_mean_replay": eta*a*survival2,
        "optical_minus_one_quanta_event_probability_lower": first_down,
        "early_replayed_close_without_count": p_false_replay, "early_true_close_without_count":0.,
        "latency_bias_bound_in_replay_probability":latency_bias,
        "trials_per_arm_sufficient_per_Hoeffding_95pct":samples,
        "number_cutoff_crossing_probability_upper":bound_cross
    }


def compare(x, y):
    for key, value in x.items():
        assert key in y
        np.testing.assert_allclose(value, y[key], rtol=2e-9,atol=1e-35)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    v = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result = simulate(v,v["number_cap"],v["rk4_steps"])
    refined = simulate(v,v["refined_number_cap"],v["rk4_refined_steps"])
    compare({k:z for k,z in result.items() if "cutoff" not in k},refined)
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("PASS: independent replay, signed energy, stopping record and cutoff refinement")
    else:
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
