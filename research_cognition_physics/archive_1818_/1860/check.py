"""Closed spherical payout in flight. Label outgoing rays by the emitting clock."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_bytes())
NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)


def integrate(fun, left, right):
    width = (right - left) / 2
    return width * sum(w * fun(left + width * (z + 1)) for z, w in zip(NODES, WEIGHTS))


def close(left, right, absolute=4e-12):
    assert math.isclose(left, right, rel_tol=3e-11, abs_tol=absolute), (left, right)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return round(float(value), 14) or 0.0


def cumulative_and_density(front, x):
    if front:
        return 6*x*x - 8*x**3 + 3*x**4, 12*x*(1-x)**2
    return 4*x**3 - 3*x**4, 12*x*x*(1-x)


def surface(left_mass, right_mass, radius):
    left = math.sqrt(1 - 2*left_mass/radius)
    right = math.sqrt(1 - 2*right_mass/radius)
    density = (right_mass-left_mass)/(2*math.pi*radius**2*(left+right))
    # This form avoids a subtraction of nearly equal static curvatures.
    pressure = density * (1/(left*right)-1)/4
    return density, pressure


def run():
    old = runpy.run_path(str(HERE / CONFIG["parent"]))
    archive = old["run"]()
    p = old["CFG"]
    fixture, radii = p["new_static_fixture"], p["radii"]
    a, b, ref = [radii[name] for name in ("inner", "outer", "reference")]
    probe = radii["midpoint_clock"]
    source = archive["source"]
    e = source["single_X_energy"] * fixture["geometry_length_per_KG_energy"]
    mu0, outer_mass = fixture["inner_proper_mass_length_base"], fixture["total_ADM_mass_length"]
    duration = CONFIG["source_clock_duration"]
    sample = CONFIG["comparison_emission_fraction"]

    def mass(mu):
        return mu - mu*mu/(2*a)

    def f(m, radius):
        return 1 - 2*m/radius

    m_first, m_last = mass(mu0+e), mass(mu0)
    close(m_first, archive["inner_placement"]["intermediate_mass"])
    close(m_last, archive["outer_placement"]["intermediate_mass"])
    exterior_clock_factor = math.sqrt(f(outer_mass, ref)/f(outer_mass, b))

    def fluence(m, radius):
        return 2*(m_first-m)/(math.sqrt(f(m_first,radius))+math.sqrt(f(m,radius)))

    def local_state(front, t):
        fraction, density = cumulative_and_density(front, t/duration)
        return mass(mu0+e*(1-fraction)), e*density/duration

    def arrival_ratio(m, r):
        return math.sqrt(f(m, r)/f(m, a))

    def support(m, power):
        fa, fb = f(m,a), f(m,b)
        sa, pa = surface(0, m, a)
        sb, pb = surface(m, outer_mass, b)
        cap_a = 8*math.pi*a*math.sqrt(fa)*(sa-pa)
        cap_b = 8*math.pi*b*fb**1.5*(sb+pb)/fa
        p_dyn_a = pa + power/(8*math.pi*a*math.sqrt(fa))
        p_dyn_b = pb - power*fa/(8*math.pi*b*fb**1.5)
        return cap_a, cap_b, p_dyn_a/sa, p_dyn_b/sb

    for r in (a,probe,b):
        for name in CONFIG["profiles"]:
            front = name == "front_loaded"
            def detector_energy(t):
                m, source_power = local_state(front,t)
                return source_power/arrival_ratio(m,r)
            close(integrate(detector_energy,0,duration), fluence(m_last,r))
    close(fluence(m_last,b), archive["active_branch"]["outer_proper_mass_gain"])
    close(fluence(m_last,a), e)
    # Uniform lower envelope on the surface material's permitted source power.
    # At the inner wall density is smallest for m_last, p/sigma largest for m_first.
    # At the outer wall density is smallest for m_first and p is nonnegative.
    lower_inner = (8*math.pi*a*math.sqrt(f(m_first,a))*surface(0,m_last,a)[0]
                   *(1-surface(0,m_first,a)[1]/surface(0,m_first,a)[0]))
    lower_outer = (8*math.pi*b*f(m_first,b)**1.5 * surface(m_first,outer_mass,b)[0]
                   / f(m_last,a))
    lower_power = min(lower_inner,lower_outer)
    profile_peak = e/duration*16/9
    assert profile_peak < lower_power
    shortest = integrate(lambda mu: 1/min(support(mass(mu),0)[:2]), mu0, mu0+e)
    close(integrate(lambda mu: 1/min(support(mass(mu),0)[:2]), mu0, mu0+e/2)
          + integrate(lambda mu: 1/min(support(mass(mu),0)[:2]), mu0+e/2, mu0+e), shortest)
    runs = {}
    for name in CONFIG["profiles"]:
        front = name == "front_loaded"
        m, source_power = local_state(front, sample*duration)
        ratios = {key:arrival_ratio(m,r) for key,r in (("middle",probe),("outer",b))}
        k2 = ratios["middle"]**2
        close((k2-1)/(2*(k2/a-1/probe)), m)
        close((k2-1)/(ratios["outer"]**2-1), (1/a-1/probe)/(1/a-1/b))
        receiver_powers = {key:source_power/k**2 for key,k in ratios.items()}
        for key,r in (("middle",probe),("outer",b)):
            power_from_T = (f(m,a)*source_power)/f(m,r)
            close(receiver_powers[key],power_from_T)
        dur_u = integrate(lambda t: 1/math.sqrt(f(local_state(front,t)[0],a)),0,duration)
        cut = a+dur_u+1
        assert cut-a>dur_u and cut-b<0
        received_duration = integrate(lambda t: arrival_ratio(local_state(front,t)[0],b),0,duration)
        cap_a, cap_b, pa, pb = support(m,source_power)
        runs[name] = dict(mass_at_marker=m,source_power_at_marker=source_power,
                          middle_K_squared=k2,outer_K_squared=ratios["outer"]**2,
                          received_proper_energy_at_marker={key:fluence(m,r) for key,r in
                                                            (("middle",probe),("outer",b))},
                          receiver_power_at_marker=receiver_powers,
                          wall_pressure_over_density_at_marker=[pa,pb],
                          source_power_limits_at_marker=[cap_a,cap_b],pulse_width_retarded=dur_u,
                          spacelike_cut_u_plus_r=cut,outer_arrival_interval=received_duration,
                          external_marker_arrival_interval=received_duration*exterior_clock_factor)
    early,late = runs["front_loaded"],runs["back_loaded"]
    close(early["source_power_at_marker"],late["source_power_at_marker"])
    gap = early["received_proper_energy_at_marker"]["outer"] - late["received_proper_energy_at_marker"]["outer"]
    clock_gap = abs(early["middle_K_squared"]-late["middle_K_squared"])
    assert gap > 2*CONFIG["calorimeter_absolute_error_length"]
    assert clock_gap > 2*CONFIG["single_squared_arrival_rate_error"]
    # No external mass change; the distant receiver separately clocks faint labels.
    coord_light_time = ref-b+2*outer_mass*math.log((ref-2*outer_mass)/(b-2*outer_mass))
    return clean(dict(active_payment=dict(inner_local=e,annulus_mass=m_first-m_last,
                          middle_local=fluence(m_last,probe),outer_local=fluence(m_last,b),
                          outer_extra_required_for_equal_local_deposit=e-fluence(m_last,b),
                          ADM_outside=outer_mass),
                      source_denominators=dict(per_ready_44=source["P_paid_X_per_four_four"],
                          per_raw_parent=source["P_paid_X_per_original_parent_trial"]),
                      geometry=dict(holdout_ratio=(1/a-1/probe)/(1/a-1/b),
                          external_schwarzschild_coordinate_leg_time=coord_light_time,
                          outside_marker_to_outer_clock_interval_ratio=exterior_clock_factor),
                      bounded_support=dict(time_infimum_inner_proper=shortest,
                          certified_cap_at_least_over_whole_interval=lower_power,
                          source_power_peak=profile_peak),
                      histories=runs,differences=dict(mid_marker_outer_energy_gap=gap,
                          mid_marker_middle_K_squared_gap=clock_gap,
                          complete_four_four_outer_energy_gap=gap*source["P_paid_X_per_four_four"],
                          complete_raw_outer_energy_gap=gap*source["P_paid_X_per_original_parent_trial"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise AssertionError("1860 archived states or geometric readings changed")
        print("1860 PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
