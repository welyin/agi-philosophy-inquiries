"""3741: stationary spectral overlap and time-tagged common preparations."""

import argparse
import cmath
import json
import math
from pathlib import Path


def agm(a, b):
    for _ in range(14):
        a, b = (a+b)/2, math.sqrt(a*b)
    return a


def affinity(a, b, detuning):
    d = math.hypot(detuning, a+b)
    z = 2*math.sqrt(a*b)/d
    return z/agm(1.0, z)


def affinity_enclosure(a, b, detuning, grid=16384):
    # Cauchy cell masses bound the integral from above by Cauchy-Schwarz.
    # The integrand is bounded below by the product of each density's cell minima.
    centers, widths = (0, detuning), (a,b)
    edges = {-math.inf, math.inf}
    for center, width in zip(centers, widths):
        edges.update(center + width*math.tan(math.pi*(i/grid-.5)) for i in range(1, grid))
    edges = sorted(edges)
    lo, hi = 0.0, 0.0
    for left,right in zip(edges,edges[1:]):
        cell = [(math.atan((right-c)/w)-math.atan((left-c)/w))/math.pi for c,w in zip(centers,widths)]
        hi += math.sqrt(cell[0]*cell[1])
        if math.isfinite(left) and math.isfinite(right):
            mins = [w/(math.pi*(max(abs(left-c),abs(right-c))**2+w*w)) for c,w in zip(centers,widths)]
            lo += (right-left)*math.sqrt(mins[0]*mins[1])
    return [lo, hi]


def result():
    # MHz and microseconds throughout. Widths are HWHM in ordinary frequencies.
    f_a, f_b, t_a, t_b = 5247.4, 5255.5, 1.3, 1.9
    delta = f_b-f_a
    a, b = 1/(4*math.pi*t_a), 1/(4*math.pi*t_b)
    bound = affinity(a,b,delta)
    numerical = affinity_enclosure(a,b,delta)
    assert numerical[0] < bound < numerical[1]
    assert numerical[1]-numerical[0] < .001
    gamma = .5*(1/t_a+1/t_b)
    omega = 2*math.pi*delta
    rate = gamma+1j*omega
    common_force = math.sqrt(1/(t_a*t_b))/abs(rate)
    gates = []
    for gate in [.04,.08,1/delta,.5,1,20]:
        h = (1-cmath.exp(-rate*gate))/(rate*gate)
        compensated = -math.expm1(-gamma*gate)/(gamma*gate)
        gates.append({"window_us":gate, "initial_correlation_window_real": h.real,
                      "initial_correlation_window_imag": h.imag,
                      "initial_correlation_visibility_max_over_phase": abs(h),
                      "with_beat_referenced_LO": compensated})
    n_a, n_b = .135,.066
    return {"lifetime_only_RWA": {"linewidth_hwhm_MHz": [a,b], "detuning_MHz": delta,
               "stationary_normalized_overlap_upper": bound, "integral_enclosure": numerical,
               "if_total_T2_were_0p5us_each_sensitivity_only": affinity(1/math.pi,1/math.pi,delta),
               "same_broadband_drive_normalized_abs_C": common_force,
               "stationary_time_delay_0p1us_B_later_factor": math.exp(-.1/(2*t_a))},
            "pulsed_shared_preparation": {"C0_max_with_SI_read_window_illustrative_marginals": math.sqrt(n_a*n_b),
               "local_phase_free_decay_time_us": 1/gamma, "one_beat_us": 1/delta, "rectangular_gates": gates},
            "causal_geometry": {"chip_spacing_m": .2, "minimum_speed_if_A_trigger_reaches_B_in_100ns_m_per_s":2e6,
               "flight_us_at_10000m_per_s_illustrative": 20, "vacuum_light_flight_ns": .2/299792458*1e9}}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    path = Path(__file__).with_name("independent_results.json")
    data = result()
    if arg.parse_args().check:
        def close(x,y):
            if isinstance(y,dict):
                return x.keys()==y.keys() and all(close(x[k],v) for k,v in y.items())
            if isinstance(y,list):
                return len(x)==len(y) and all(close(i,j) for i,j in zip(x,y))
            return math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-15)
        if not close(json.loads(path.read_text(encoding="utf-8")),data):
            raise SystemExit("3741 independent mismatch")
        print("3741 independent OK")
    else:
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
