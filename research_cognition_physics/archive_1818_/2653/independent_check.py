"""Four registered weights, axis clocks, nonzero remainder and a competing inventory."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def turn():
    lo, hi = .4, .5
    for _ in range(60):
        q = (lo+hi)/2
        photon = math.sqrt((4*math.exp(-2*q) + math.exp(2*q))/5)
        if photon + q*q/2 < 1:
            lo = q
        else:
            hi = q
    return (lo+hi)/2


def points(q):
    a,b = math.exp(q),math.exp(-q)
    return np.array([[a,0,0],[-a,0,0],[0,b,0],[0,-b,0]])


def potential(q, station):
    return np.sum(1/np.linalg.norm(station - points(q),axis=1))


def run():
    # Length in ell, potential in m/ell, light speed one, spring K=Delta, t*=4000 ell.
    R,a,tstar = 8.,2.,4000.
    G = 1e-11  # G_scalar*m/ell
    m_over_delta = 1e6
    q = turn()
    x,y,d = [R*np.array(v) for v in ([1.,0,0],[0,1.,0],[1/math.sqrt(2),1/math.sqrt(2),0])]
    gap = potential(q,x)-potential(q,y)-potential(-q,x)+potential(-q,y)
    axis = lambda u: 2*R / (R**2-math.exp(2*u)) + 2/math.sqrt(R**2+math.exp(-2*u))
    assert np.isclose(gap, 2*(axis(q)-axis(-q)))
    assert abs(potential(q,d)-potential(-q,d)) < 1e-14
    # Register an independent source-coordinate readout error in addition to the turn-window drift.
    q_error = 0.0003
    window = .02 + a/tstar
    q_rate = (1+q)*window
    q_spread = (1+q)*window**2/2 + q_error
    velocity = math.exp(q+q_error)*q_rate/tstar
    position = math.exp(q+q_error)*q_spread
    dyn = 16*((math.exp(math.atanh(velocity))-1)/(R-a)+position/(R-a)**2)
    tv, tv_rate = .08, .0001
    even_static = (2/R)*(a/R)**2/(1-(a/R)**2)*tv
    time_shift = 2*a/(R-a)*tv_rate
    measured_err = .002
    total = dyn + even_static + time_shift + measured_err
    assert gap > 2*total > 0
    # Extra equal-mass opposite pairs exchange the x and y configurations in the competing boxes.
    rival_per_mass = 2*(R/(R**2-a*a) - 1/math.sqrt(R**2+a*a))
    rival = gap/rival_per_mass
    assert 2*rival > tv
    # Independent maximum force from the registered four moving weights (excludes mounts).
    max_radius, min_distance = math.exp(q), 2*math.exp(-q)
    force_bound = (6 * 2*max_radius / min_distance**2) * G * m_over_delta
    assert force_bound < .00012
    return {k: float(format(v, ".13g")) for k,v in {
        "q_abs_at_turn":q, "point_mass_difference_m_over_ell":gap, "diagonal_difference":0,
        "nominal_clock_log_difference_magnitude":G*gap, "mass_retardation_and_q_error":dyn,
        "static_remaining_mass_trace_error":even_static, "remaining_trace_time_error":time_shift,
        "instrument_error_in_potential_units":measured_err, "total_error_in_potential_units":total,
        "competitor_mass_in_units_m":rival, "force_bound_in_spring_energy_units":force_bound}.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run()
    target=HERE/"independent_results.json"
    if args.check:
        assert data==json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2653 independent",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
