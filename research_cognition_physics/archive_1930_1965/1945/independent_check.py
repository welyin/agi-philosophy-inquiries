"""Quantum return and force phase of the two actual standing-wave modes."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def pulse_results(omega, starts, width):
    single = 2*math.sin(omega*width/2)/omega * cmath.exp(1j*omega*width/2)
    integrals = [single*cmath.exp(1j*omega*t) for t in starts]
    self_area = (omega*width-math.sin(omega*width))/omega**2
    cross = sum((x*y.conjugate()).imag for i,x in enumerate(integrals) for y in integrals[:i])
    return sum(integrals), len(starts)*self_area+cross


def midpoint_check(omega, starts, width):
    n = 1024
    cumulative = 0j
    area = 0.
    for start in starts:
        for i in range(n):
            part = width/n*cmath.exp(1j*omega*(start+(i+.5)*width/n))
            area += (part*cumulative.conjugate()).imag
            cumulative += part
    return cumulative, area


def measure(mode, setup):
    lam = 4*math.sin(math.pi*mode/setup["stations"])**2
    frequencies = [math.sqrt((setup["edge_stiffness"]*lam + extra)/setup["uniform_mass"])
                   for extra in (0, 2*setup["joint_stiffness"])]
    delays = [math.pi/w for w in frequencies]
    starts = sorted([0, *delays, sum(delays)])
    width = 1.0
    assert all(a+width <= b for a,b in zip(starts, starts[1:]))
    gs = [math.sqrt(lam/(4*setup["uniform_mass"]*w)) for w in frequencies]
    by_mode = [pulse_results(w, starts, width) for w in frequencies]
    for w,(value, area) in zip(frequencies,by_mode):
        numerical, numerical_area = midpoint_check(w, starts, width)
        assert abs(value) < 1e-12 and abs(numerical-value) < 1e-9
        assert abs(numerical_area-area) < 7e-6
    mixed = 2*sum(sign*g*g*row[1] for sign,g,row in zip((1,-1),gs,by_mode))
    drift = .01
    # Simultaneous frequency errors; true normalizations use the true frequency.
    # Compare 01 or 10 to 00 so that each source-mode load differs by one.
    max_alpha = [g/math.sqrt(1-drift)*4*width*math.sin(math.pi*drift/2) for g in gs]
    nbar = 2.
    thermal_visibility = math.exp(-(.5+nbar)*sum(a*a for a in max_alpha))
    drifted = [pulse_results(w*(1+drift), starts, width) for w in frequencies]
    drifta = [g/math.sqrt(1+drift)*abs(row[0]) for g,row in zip(gs,drifted)]
    assert all(a <= b for a,b in zip(drifta,max_alpha))
    partial = [pulse_results(w, starts[:1], width) for w in frequencies]
    beta = [g*abs(row[0]) for g,row in zip(gs,partial)]
    visible_partial = math.exp(-(.5+nbar)*sum(a*a for a in beta))
    return {"omega_common_difference": frequencies, "half_delays": delays, "starts": starts,
            "duration": starts[-1]+width, "min_duration_nonnegative_slow": delays[0],
            "peak_and_total_positive_pulse_area": [1.,4*width],
            "spin_motion_couplings": gs, "areas": [row[1] for row in by_mode],
            "mixed_phase_rad": mixed, "conditional_fringe_Y_after_local_phase_cal": math.sin(mixed),
            "max_displacements_at_1pct_frequency_error_10_vs_00": max_alpha,
            "robust_visibility_10_vs_00_at_thermal_occupation_two": thermal_visibility,
            "actual_visibility_both_plus_1pct": math.exp(-(.5+nbar)*sum(a*a for a in drifta)),
            "one_pulse_visibility_10_vs_00_nbar2": visible_partial,
            "phase_actual_if_both_plus_1pct": 2*sum(s*g*g/(1+drift)*row[1]
                for s,g,row in zip((1,-1),gs,drifted)),
            "one_pulse_mean_energy_extra_10_vs_thermal_baseline": sum(w*a*a for w,a in zip(frequencies,beta))}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.11g}") if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    base = Path(__file__).resolve().parent
    setup = json.loads((base/"inputs.json").read_bytes())
    outputs = {key: measure(setup[key], setup) for key in ("training_mode","heldout_mode")}
    raw = (json.dumps(rounded(outputs), indent=2, sort_keys=True)+"\n").encode()
    result = base/"independent_results.json"
    if parser.parse_args().check:
        if raw != result.read_bytes():
            raise SystemExit("1945 archived return differs")
    else:
        result.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
