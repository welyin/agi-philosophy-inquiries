"""Finite neutral charged-shell fission and a three-radius tidal holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def metric(m, q, r):
    return 1-2*m/r+(q/r)**2


def tidal(m, q, r):
    return (m-q*q/r)/r**3


def check_shell(m0,q0,m1,q1,mu,r,velocity):
    left = math.sqrt(metric(m0,q0,r)+velocity**2)
    right = math.sqrt(metric(m1,q1,r)+velocity**2)
    assert left > right > 0
    assert math.isclose(left-right,mu/r,abs_tol=2e-14)


def rounded(x):
    return round(x,12) or 0.


def run():
    m, Q, M, b, q = 1., .4, 2.1, 12., .08
    radii = (5.,7.,9.)
    gamma = 1.25
    sinh = math.sqrt(gamma**2-1)
    f0, f2 = metric(m,Q,b), metric(M,0.,b)
    parent = b*(math.sqrt(f0)-math.sqrt(f2))
    mu = parent/(2*gamma)
    check_shell(m,Q,M,0.,parent,b,0.)
    assert abs(parent-2*mu*gamma) < 1e-15
    cases = {}
    payments = []
    for sign in (1,-1):
        core, middle = sign*Q, sign*Q+q
        assert mu > max(abs(q),abs(middle))
        xi = middle**2-core**2
        mass_jump = mu*gamma*math.sqrt(f0)+(xi-mu**2)/(2*b)
        m1 = m+mass_jump
        inner_velocity, outer_velocity = -sinh*math.sqrt(f0), sinh*math.sqrt(f2)
        check_shell(m,core,m1,middle,mu,b,inner_velocity)
        check_shell(m1,middle,M,0.,mu,b,outer_velocity)
        assert math.isclose(q-middle,-core,abs_tol=1e-15)
        # Analytic bounds over all first-shell positions [r_min,b] and all
        # second-shell positions >=b. The unsquared junction signs are kept.
        def beta_in(r):
            return (mass_jump-(xi-mu**2)/(2*r))/mu
        lower_beta = min(beta_in(radii[0]), beta_in(b))
        inward_min_speed2 = lower_beta**2-f0
        assert min(f0,1-2*m1/radii[0])>0 and radii[0]>Q**2/m
        assert lower_beta > mu/radii[0] and inward_min_speed2>0
        outer_min_speed2 = ((M-m1)/mu)**2-1
        assert outer_min_speed2>0 and (M-m1)/mu>mu/b
        for r in radii:
            v = -math.sqrt(beta_in(r)**2-metric(m,core,r))
            check_shell(m,core,m1,middle,mu,r,v)
        z = [r**4*(tidal(m1,middle,r)-tidal(m,core,r)) for r in radii]
        fit_e = (z[2]-z[0])/(radii[2]-radii[0])
        fit_xi = fit_e*radii[0]-z[0]
        assert math.isclose(fit_e,mass_jump,abs_tol=2e-14)
        assert math.isclose(fit_xi,xi,abs_tol=2e-14)
        assert math.isclose(z[1],(z[0]+z[2])/2,abs_tol=2e-14)
        cases[str(sign)] = {
            "charge_carrier_and_recoiling_shell":[rounded(q),rounded(-middle)],
            "intermediate_RN_mass_increase":rounded(mass_jump),
            "inward_speed_squared_lower_bound":rounded(inward_min_speed2),
            "outward_speed_squared_lower_bound":rounded(outer_min_speed2),
            "enclosed_charge_squared_change_from_two_neutral_stations":rounded(fit_xi),
            "registered_r4_tidal_differences":list(map(rounded,z)),
            "middle_station_tidal_difference":rounded(z[1]/radii[1]**4),
            "exterior_probe_mass_charge":[M,0.]}
        payments.append(mass_jump)
    assert math.isclose(payments[0]-payments[1],2*Q*q/b,abs_tol=2e-14)
    dz = .01
    return {"geometric_units_scale_L0":1,"radii":radii,"launch_radius":b,
            "initial_core_RN_mass_and_charge_magnitude":[m,Q],
            "incoming_proper_mass":rounded(parent),"each_daughter_proper_mass":rounded(mu),
            "local_parent_rest_energy_spent_on_both_kinetic_energies":rounded(parent-2*mu),
            "equal_mass_jump_alternative_local_energy_plus_minus":rounded(-2*Q*q/(b*math.sqrt(f0))),
            "signed_outward_local_momenta_of_daughters":[rounded(-mu*sinh),rounded(mu*sinh)],
            "mass_jump_difference":rounded(payments[0]-payments[1]),"cases":cases,
            "registered_each_r4_difference_error":dz,
            "enclosed_q_squared_change_error":rounded(dz*(radii[2]+radii[0])/(radii[2]-radii[0])),
            "third_station_r4_holdout_residual_error":2*dz}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    raw=(json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    result=HERE/"independent_results.json"
    if args.check:
        assert result.read_bytes()==raw,"stored neutral shell comparison differs"
    else:
        result.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
