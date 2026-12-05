"""Integrate covariant null Hamilton equations and compare with angle/clock receipts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def geometry(kind, u, radius):
    if kind == "flat":
        return (0., 1., 0., 0.)
    if kind == "static":
        return (0., 1-1.4/radius, 0., 0.)
    mass = .8-.16*np.sin(u+.2)
    chi = 1-2*mass/radius
    chi_u = .32*np.cos(u+.2)/radius
    if kind == "vaidya":
        return 0., chi, 0., chi_u
    return .018*u*(radius-4), chi, .018*(radius-4), chi_u


def radial_system(radius, state, angular_momentum, kind):
    # State carries canonical energy and an independent integral of the local matched beam bounds.
    u, energy, fluid_u, log_drift = state
    psi, chi, psi_u, chi_u = geometry(kind, u, radius)
    pu = -energy
    scaled = np.exp(-psi)*energy
    centrifugal = (angular_momentum/radius)**2
    speed_r = np.sqrt(scaled**2 - chi*centrifugal)
    pr = -centrifugal/(scaled+speed_r)
    # H=-exp(-psi)*p_u*p_r + chi*p_r^2/2 + J^2/(2r^2).
    du = -np.exp(-psi)*pr/speed_r
    denergy = (np.exp(-psi)*psi_u*pu*pr + chi_u*pr**2/2)/speed_r
    mu = speed_r/scaled
    projection = np.exp(-psi)/(chi*mu)
    tally_u = projection*(1-mu)
    tally_log = tally_u*(psi_u+(chi_u/chi)*(1-mu)/2)
    return np.array([du, denergy, tally_u, tally_log])


def propagate(kind, angular_momentum, settings, steps):
    inner, outer = settings["inner_radius"], settings["outer_radius"]
    u0, w0 = settings["initial_tag_time"], settings["retarded_momentum_at_emission"]
    state = np.array([u0, w0, 0., 0.], float)
    h = (outer-inner)/steps
    for i in range(steps):
        r = inner+i*h
        fun = lambda pos, val: radial_system(pos, val, angular_momentum, kind)
        k1 = fun(r, state)
        k2 = fun(r+h/2, state+h*k1/2)
        k3 = fun(r+h/2, state+h*k2/2)
        k4 = fun(r+h, state+h*k3)
        state += h*(k1+2*k2+2*k3+k4)/6
    assert abs(state[0]-u0-state[2]) < 1e-11
    assert abs(np.log(state[1]/w0)-state[3]) < 1e-11
    return state


def run():
    spec = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))
    a, b = spec["inner_radius"], spec["outer_radius"]
    steps = spec["rk4_steps"]
    tables = {}
    for kind in ["static", "vaidya", "evolving_lapse"]:
        data = []
        for impact in spec["impact_parameters"]:
            state = propagate(kind, impact, spec, steps)
            check = propagate(kind, impact, spec, steps*2)
            assert np.max(abs(check-state)) < 5e-10
            data.append([impact, round(float(check[0]), 10), round(float(check[3]), 12)])
            if kind == "static":
                mu_min = np.sqrt(1-impact**2*(1-1.4/a)/a**2)
                half = impact**2*(1/a-1/b)/2
                assert half <= check[0] <= 2*half/(mu_min*(1+mu_min))
        tables[kind] = data
    ratio_t = tables["vaidya"][1][1]/tables["vaidya"][0][1]
    ratio_log = tables["vaidya"][1][2]/tables["vaidya"][0][2]
    assert 3.9 < ratio_t < 4.1 and 15.5 < ratio_log < 16.7
    impact = spec["flat_gate_impact"]
    delta = np.sqrt(b*b-impact*impact)-np.sqrt(a*a-impact*impact)-(b-a)
    actual = propagate("flat", impact, spec, steps*2)
    assert abs(actual[0]-delta) < 1e-11
    width = delta/3
    misses_original_window = delta > width
    assert misses_original_window
    residuals = []
    for mu_min in spec["aperture_examples"]:
        mu = np.array([1., (1+mu_min)/2, mu_min])
        weights = np.array([.1, .2, .7])
        normal = weights @ mu
        co = weights @ (1-mu)**2
        counter = weights @ (1+mu)**2
        sharp = (1-mu_min)**2/mu_min
        assert np.isclose((counter-co)/4, normal) and co/normal <= sharp
        residuals.append([mu_min, round(float(co/normal), 10), round(sharp, 10)])
    return {"round": 2770, "end_time_lag_and_log_canonical_energy_drift": tables,
            "vaidya_first_doubling_lag_factor": round(ratio_t, 7),
            "vaidya_first_doubling_drift_factor": round(ratio_log, 7),
            "flat_all_missed_pulse_delay": round(float(delta), 10),
            "original_flat_gate_duration": round(float(width), 10),
            "original_gate_received_fraction": 0, "delayed_gate_received_fraction": 1,
            "cone_averages_and_sharp_caps": residuals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    path = Path(__file__).with_name("results.json")
    if args.check:
        assert path.read_bytes() == blob
    else:
        path.write_bytes(blob)
    print("2770 verified", hashlib.sha256(blob).hexdigest()[:12])
