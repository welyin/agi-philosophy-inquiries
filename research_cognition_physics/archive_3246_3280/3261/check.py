"""Conditional two-photon polarization after exponential exciton precession."""
import argparse
import cmath
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def coherence(period, tau, width):
    omega = math.tau / period
    exponent = -1 / tau + 1j * omega
    return (1 - cmath.exp(exponent * width)) / (
        (1 - 1j * omega * tau) * -math.expm1(-width / tau))


def direct_check(period, tau, width):
    steps = 16000
    dt = width / steps
    integral = 0j
    weight = 0.
    for j in range(steps):
        t = (j + .5) * dt
        p = math.exp(-t / tau)
        integral += p * cmath.exp(1j * math.tau * t / period)
        weight += p
    assert abs(integral / weight - coherence(period, tau, width)) < 6e-8


def transfer(period, tau, width, w0, c0):
    return c0 * abs(coherence(period, tau, width) / coherence(period, tau, w0))


def rounded(data):
    if isinstance(data, dict):
        return {k: rounded(v) for k, v in data.items()}
    if isinstance(data, list):
        return [rounded(v) for v in data]
    return float(f"{data:.10g}") if isinstance(data, float) else data


def run():
    inp = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    h, source = inp["h_microeV_ns"], inp["lettner"]
    tau = source["lifetime_ns_approximate"]
    pairs = {}
    for cfg in source["conditions"]:
        d, dd = cfg["PL_microeV"]
        p, dp = cfg["period_ns"]
        # Joint rectangle of reported marginal ±2 widths; no Gaussian covariance assumed.
        scale = [h / ((p+2*dp)*(d+2*dd)), h / ((p-2*dp)*(d-2*dd))]
        pairs[cfg["name"]] = {
            "period_PL_ns": h/d, "beat_effective_microeV": h/p,
            "PL_to_beat_energy_scale": h/(d*p), "scale_two_width_box": scale,
            "ideal_long_bin_C_from_beat": abs(coherence(p, tau, 2.048))}
        direct_check(p, tau, 2.048)
    assert pairs["high"]["scale_two_width_box"][0] > pairs["medium"]["scale_two_width_box"][1]
    low = source["conditions"][-1]
    p, dp = low["period_ns"]
    cal = source["low_calibration"]
    w0 = cal["width_ns"]
    c0, dc = cal["concurrence"]
    low_checks = []
    for gate in source["low_checks"]:
        w = gate["width_ns"]
        # Only sensitivity to listed beat period and short-gate uncertainty, fixed nominal tau.
        corners = [transfer(p1, tau, w, w0, c1) for p1 in (p-dp,p+dp) for c1 in (c0-dc,c0+dc)]
        low_checks.append({
            "width_ns":w,"C_conditional_from_beat":transfer(p,tau,w,w0,c0),
            "corner_span_conditional": [min(corners),max(corners)],
            "C_conditional_from_PL":transfer(h/low["PL_microeV"][0],tau,w,w0,c0),
            "ideal_pair_fraction_from_zero": -math.expm1(-w/tau),
            "reported_approximate_C":gate["approx_concurrence"],
            "reported_recorded_fraction":gate["approx_fraction_recorded"]})
    nw = inp["versteegh"]
    tau, dtau = nw["lifetime_ns"]
    period = h/nw["PL_microeV"]
    w0, _, c0, dc, _, _ = nw["rows"][0]
    nw_checks = []
    for w, f, obs, err, bell, dbell in nw["rows"]:
        direct_check(period, tau, w)
        fit = transfer(period,tau,w,w0,c0)
        corners = [transfer(period,t,w,w0,c) for t in (tau-dtau,tau+dtau) for c in (c0-dc,c0+dc)]
        nw_checks.append({"w_ns":w, "ideal_C":abs(coherence(period,tau,w)),
                          "C_from_short_window":fit,"corner_span":[min(corners),max(corners)],
                          "observed_C":obs,"obs_minus_pred":obs-fit,"C_reported_width":err,
                          "effective_visibility":obs/abs(coherence(period,tau,w)),
                          "ideal_pair_fraction_from_zero":-math.expm1(-w/tau),"recorded_fraction":f,
                          "Bell_F":bell,"separable_margin":bell-0.5})
    return rounded({"lettner_comparison":pairs,"lettner_conditional_low_checks":low_checks,
                    "versteegh_spectrum_period_ns":period,"versteegh_checks":nw_checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "results.json"
    values = run()
    if args.check:
        if values != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3261 saved results differ")
        print("3261 verified")
    else:
        path.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
