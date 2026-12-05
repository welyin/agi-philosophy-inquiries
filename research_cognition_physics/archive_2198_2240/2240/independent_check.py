"""Compact conserved source invisible to exterior geometry in linearized gravity."""
import argparse
import hashlib
import json
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
NODES, WEIGHTS = leggauss(16)


def shell(radius):
    if radius <= .5:
        return 1., 0., 0.
    if radius >= 1.:
        return 0., 0., 0.
    t = 2*radius-1
    profile = 1-10*t**3+15*t**4-6*t**5
    first = -60*t**2*(1-t)**2
    second = -240*t*(1-t)*(1-2*t)
    return profile, first, second + 2*first/radius


def integral(function, cuts):
    total = 0.
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        width = (right-left)/2
        for node, weight in zip(NODES, WEIGHTS, strict=True):
            r = left+(node+1)*width
            total += width*weight*function(r)
    return float(total)


def solve():
    cuts = (0., .5, (1+1/sqrt(3))/2, 1.)
    volume = integral(lambda r: 4*pi*r*r*shell(r)[0], cuts)
    lap = integral(lambda r: 4*pi*r*r*shell(r)[2], cuts)
    absolute = integral(lambda r: 4*pi*r*r*abs(shell(r)[2]), cuts)
    inertia_lap = integral(lambda r: 4*pi*r**4*shell(r)[2], cuts)
    assert abs(lap)<1e-12 and abs(inertia_lap-6*volume)<1e-12
    assert abs(absolute/(8*pi)-20/9)<1e-13
    # In units L=c=1, with c^4*psi0/(4*pi*G) divided out.
    trace = lambda time: -3*volume*pi**2*cos(pi*time)/2+2*lap
    half_ramp = 2*integral(trace, (0., .5))
    full_ramp = integral(trace, (0., 1.))
    assert abs(half_ramp+3*pi*volume)<1e-11 and abs(full_ramp)<1e-12
    external_force = integral(lambda r: -4*pi*r*r*shell(r)[2]/2**2, cuts)
    assert abs(external_force)<1e-12
    # The stress is transverse; test static, time dependent and null Fourier directions.
    metric = np.diag([-1,1,1,1])
    for k in ([0,1,2,3], [5,0,0,2], [1,0,0,1]):
        normal = np.asarray(k)
        lower = metric @ normal
        field = np.outer(lower, lower)-metric*(normal@lower)
        assert not np.any(normal@field)
    u, du, lap_u = shell(.75)
    assert np.allclose((u,du,lap_u), (.5,-3.75,-10))
    old = json.loads((HERE.parent/'2234/results.json').read_bytes())
    c = 2*old['sealed_orthogonal_earlier_heat_record_best_Bell']-1
    def fidelity(profile):
        overlap = abs(cos(pi*profile/2))
        return (1+sqrt(c*c+(1-c*c)*overlap**2))/2
    # The budget is the complete positive energy that can differ between preparations.
    constants = json.loads((HERE.parent/'2238/inputs.json').read_bytes())
    g, lightspeed = constants['illustrative_G_SI'], constants['c_SI']
    sr = json.loads((HERE.parent/'2236/inputs.json').read_bytes())['printed']['Sr_reference_Hz']
    psi_bound = 9*g/(20*lightspeed**2)  # E=c² × 1 kg, L=1 m
    return {"integral_profile_over_L3":round(volume,10),"integral_signed_laplacian":0,
            "minimum_positive_energy_in_units_abs_psi_c4L_over_G":"20/9",
            "stress_trace_half_ramp_in_units_c4psi_over_4piG_times_L3_over_c2T2":round(half_ramp,9),
            "stress_trace_full_ramp_mean":0,"external_metric_change":0,
            "profile_gradient_laplacian_at_three_quarters":[u,du,lap_u],
            "Bell_if_clock_sealed_at_center_transition_or_exterior":[round(fidelity(x),9) for x in (1,.5,0)],
            "illustrative_1kg_1m_max_abs_center_clock_fraction":float(f'{psi_bound:.10g}'),
            "minimum_half_cycle_seconds_for_given_Sr_scale_and_entire_1kg_budget":float(f'{1/(2*sr*psi_bound):.10g}')}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true')
    payload = (json.dumps(solve(), indent=2)+'\n').encode()
    result = HERE/'independent_results.json'
    if cli.parse_args().check:
        if json.loads(result.read_bytes()) != json.loads(payload):
            raise ValueError('2240 independent result changed')
    else:
        result.write_bytes(payload)
    print('2240 independent', hashlib.sha256(payload).hexdigest()[:12])
