"""Dressed oscillator transfer, work-store subtraction, and an exterior volume-strain clock."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def ball(z):
    return 3*(math.sin(z)-z*math.cos(z))/z**3 if z else 1.0


def direct_sphere(k, radius, distance):
    # Integrate the outgoing Green function over a single uniform ball
    # directly in radius and polar angle, with the detector center on its axis.
    nodes, weights = np.polynomial.legendre.leggauss(20)
    total = 0j
    for t, weight in zip(nodes, weights):
        r = radius*(1+t)/2
        sep = np.sqrt(distance**2+r*r-2*distance*r*nodes)
        total += weight*r*r*np.sum(weights*np.exp(1j*k*sep)/sep)
    return 3*total/(4*radius**2)


def run(cfg):
    s, t = cfg["source"], cfg["transport"]
    kappa, gamma, eta = s["kappa"], s["common_slope"], s["dkappa_de"]
    quantum = s["planck_J_s"]*s["clock_Hz"]
    upper, lower = math.sqrt(1+kappa), math.sqrt(1-kappa)
    gap = upper-lower

    def transfer_charge(battery):
        return -quantum*((gamma-battery)*gap + eta*(1/upper+1/lower)/2)

    def closed_energy(e):
        # Eigenvalue difference, less the battery's own matched transition.
        a = math.exp(gamma*e)
        modes = np.sqrt(np.linalg.eigvalsh(a*a*np.array([[1,kappa+eta*e],[kappa+eta*e,1]])))
        return quantum*((modes[1]-modes[0])-gap*math.exp(s["battery_slope"]*e))

    step = 1e-5
    charge = transfer_charge(s["battery_slope"])
    assert math.isclose(-(closed_energy(step)-closed_energy(-step))/(2*step),charge,rel_tol=1e-8)
    assert abs(closed_energy(0))/quantum < 1e-14
    r, v, a, b = (t[key] for key in ("distance_m","c_m_s","source_radius_m","receiver_radius_m"))
    assert r > a+b

    def read(f):
        k = 2*math.pi*f/v
        volume_factor = ball(k*a)*ball(k*b)
        numeric = direct_sphere(k,a,r)*ball(k*b)
        analytical = cmath.exp(1j*k*r)*volume_factor/r
        assert abs(numeric-analytical) < 1e-11*abs(analytical)
        return charge*t["receiver_log_slope"]*k*k*analytical/(4*math.pi*t["rho_kg_m3"]*v*v)

    first, second = read(t["frequency_Hz"]), read(t["second_frequency_Hz"])
    ref, other = r, cfg["alternative"]["other_distance_m"]
    return {"battery_gap_Hz":s["clock_Hz"]*gap, "closed_charge_per_hf0":charge/quantum,
            "other_battery_charge_per_hf0":transfer_charge(s["other_battery_slope"])/quantum,
            "external_clock_re_im_fraction_per_unit_modulation":[first.real, first.imag],
            "overtone_amplitude_ratio":abs(second/first),
            "added_propagation_phase_deg":math.degrees(cmath.phase(second/first)),
            "retarded_flight_time_s":r/v,
            "external_static_scalar_ratio_by_range":{"massless":ref/other,
                "massive":ref/other*math.exp(-(other-ref)/cfg["alternative"]["range_m"])}}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
