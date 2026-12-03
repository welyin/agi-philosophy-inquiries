"""Fock-space readout of the signed parity splitting, using the actual six KG bosons."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rotate(angle, phase):
    c, s = math.cos(angle/2), -1j*math.sin(angle/2)
    return ((c, s*cmath.exp(-1j*phase)), (s*cmath.exp(1j*phase), c))


def multiply(a, b):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2))
                 for i in range(2))


def occupation(n, m, two_mode):
    amplitude = [0j]*(n+m+1)
    for a in range(n+1):
        for b in range(m+1):
            kth = a+b
            norm = math.sqrt(math.factorial(kth)*math.factorial(n+m-kth)
                             /(math.factorial(n)*math.factorial(m)))
            amplitude[kth] += (norm*math.comb(n, a)*math.comb(m, b)
                               * two_mode[0][0]**a*two_mode[1][0]**(n-a)
                               * two_mode[0][1]**b*two_mode[1][1]**(m-b))
    probs = [abs(a)**2 for a in amplitude]
    assert abs(sum(probs)-1) < 1e-12
    return probs


def measured(b, theta, beta, phase):
    action = multiply(rotate(beta, phase), rotate(theta, 0))
    if b == 0:
        return sum(p*(k-3)**2 for k, p in enumerate(occupation(3, 3, action)))
    plus, minus = occupation(3, 0, action), occupation(0, 3, action)
    return sum((k-1.5)*(p-m) for k, (p, m) in enumerate(zip(plus, minus)))


def difference(b, theta, phase=0.0):
    beta = math.pi/4 if b == 0 else math.pi/2
    return measured(b, theta, beta, phase)-measured(b, theta, -beta, phase)


def finite_beat(row, b, eps, xi, c, time):
    # Bound (omega_even + omega_odd)/2 by min-max for each parity.
    t = 1+b*b
    free_sq = t+1
    dw = eps/(1-eps) + 4*abs(c)*eps/(1-eps)**2
    dh = (abs(1+4*c)+abs(t+8*xi))*eps
    low_mean = math.sqrt((free_sq-dh)/(1+dw))
    high_mean = math.sqrt((free_sq+dh)/(1-dw))
    # Use exact analytic slope (not the rounded JSON central decimal).
    centre = t+4*xi-2*c*(3+b*b)
    err = row["analytic_finite_window_abs_error_upper"]
    assert abs(centre-row["limit"]) < 1e-7
    theta = time*eps*centre/math.sqrt(free_sq)
    bounds = [time*eps*(centre-err)/high_mean, time*eps*(centre+err)/low_mean]
    assert 0 < bounds[0] <= theta <= bounds[1] < math.pi/4
    return theta, bounds


def run():
    material = json.loads((HERE.parent/"1904/inputs.json").read_bytes())
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    main = json.loads((HERE/"results.json").read_bytes())
    assert material["shear_end"] == 4 and cfg["transverse_momenta"] == [0, 4]
    eps, time = cfg["positive_lapse_amplitude"], 10_000
    nref, mass, analyzer_time = 101, 10**11, 1_000
    v = (nref-1)/nref
    output = {}
    high_thetas = []
    for spec, c in zip(main["models"], [0, cfg["competing_ricci_kinetic_coefficient"]]):
        xi = cfg["baseline_xi"]+1.5*c
        reads = {}
        for row in spec["readings"]:
            b = row["b"]
            theta, (lo, hi) = finite_beat(row, b, eps, xi, c, time)
            theory = lambda x: 6*math.sin(2*x) if b == 0 else -6*math.sin(x)
            for x in (theta, 2*theta, -theta):
                for phase in (0.0, .23, math.pi/2, math.pi):
                    assert abs(difference(b, x, phase)-theory(x)*math.cos(phase)) < 1e-12
            # Monotone on this finite-angle box for both readouts.
            event_bounds = sorted([v*theory(lo), v*theory(hi)])
            ratio = difference(b, 2*theta)/(2*difference(b, theta))
            harmonic = 2 if b == 0 else 1
            assert abs(ratio-math.cos(harmonic*theta)) < 1e-12
            # Unknown common switching phase cancels with a third, zero-hold setting.
            for offset in (-.031, .18, .49):
                three_holds = ((difference(b,offset+2*theta,.27)+difference(b,offset,.27))
                               /(2*difference(b,offset+theta,.27)))
                assert abs(three_holds-ratio) < 1e-12
            reads[str(b)] = {
                "finite_theta_interval": [math.floor(lo*1e9)/1e9, math.ceil(hi*1e9)/1e9],
                "signed_counts_T_interval_V100over101": [
                    math.floor(event_bounds[0]*1e8)/1e8, math.ceil(event_bounds[1]*1e8)/1e8],
                "two_time_ratio_central": round(ratio, 9),
                "two_time_ratio_finite_bounds": [math.floor(math.cos(harmonic*hi)*1e8)/1e8,
                                                 math.ceil(math.cos(harmonic*lo)*1e8)/1e8]}
            if b == 4:
                high_thetas.append(theta)
        output[spec["model"]] = reads
    a, b = high_thetas
    fake_phase = math.acos(math.sin(b)/math.sin(a))
    assert abs(difference(4, a, fake_phase) - difference(4, b)) < 1e-12
    off = v*abs(difference(4, 2*a, fake_phase)-difference(4, 2*b))
    # Finite, independent per-shot preparation and the whole bounded outcome distribution.
    gap = output["curvature_kinetic"]["4"]["signed_counts_T_interval_V100over101"][0] \
        - output["curvature_mass"]["4"]["signed_counts_T_interval_V100over101"][1]
    assert gap > .20
    n = math.ceil(36*math.log(40)/.05**2)
    return {"hold_time": time, "models": output, "shared_meter_visibility": "100/101",
            "high_signed_signal_separation_min": math.floor(gap*1e8)/1e8,
            "high_trials_per_bias_for_95pct_absolute_error_0.05": n,
            "reader": {"number_of_uniform_momentum_levels": nref, "reference_mass": mass,
                       "bias_duration": analyzer_time,
                       "kinetic_Duhamel_bounded_error": analyzer_time*(2*(50+6))**2/(2*mass)},
            "same_single_hold_competitor": {"extra_high_axis_phase_rad": round(fake_phase, 9),
                       "two_hold_raw_signed_counts_difference_at_central_slopes": round(off, 9)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    raw = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    target = HERE/"independent_results.json"
    if args.check:
        if result != json.loads(target.read_bytes()):
            raise SystemExit("Stored result mismatch")
    else:
        target.write_text(raw, encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12], "six-boson signed readout")
