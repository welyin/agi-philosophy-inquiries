"""Closed ring on a plane-wave section of a periodic array; event times use a local clock."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def trial(c, sigma, prep, dt):
    n, mode = c["sites"], c["mode"]
    mass, spring = c["inertia"], c["stiffness"]
    a, omega = c["a"], c["clock_frequency"]
    temporal, spatial = a + sigma, a - sigma
    energies = np.zeros(n)
    energies[0] = omega * c["clock_action"]
    profile = np.sin(2 * np.pi * mode * np.arange(n) / n)
    record = np.zeros(n)
    momentum = np.zeros(n)
    wave_budget = c["prepared_energy"] - energies[0]
    if prep == "material":
        energies[n // 2] = wave_budget
    elif prep == "kinetic":
        momentum = np.sqrt(2 * mass * wave_budget / np.dot(profile, profile)) * profile
    elif prep == "elastic":
        # The initial local clock sits at a node of this standing wave.
        diff = np.roll(profile, -1) - profile
        mean = (np.roll(profile, -1) + profile) / 2
        lo, hi = 0., 1.
        for _ in range(64):
            amp = (lo + hi) / 2
            spring_total = np.sum(spring / 2 * (amp*diff)**2 * np.exp(spatial*amp*mean))
            if spring_total < wave_budget:
                lo = amp
            else:
                hi = amp
        record = (lo + hi) / 2 * profile
    else:
        raise ValueError(prep)

    def evaluate(y):
        q, p = y[:n], y[n:2*n]
        diff = np.roll(q, -1) - q
        edge = spring * np.exp(spatial*(q + np.roll(q, -1))/2)
        inertia_inverse = np.exp(temporal*q) / mass
        kin = inertia_inverse * p**2 / 2
        grad = edge * diff**2 / 2
        mat = np.exp(a*q)*energies
        flux = edge*diff
        impulse = (flux - np.roll(flux, 1) - temporal*kin - a*mat
                   - spatial/2*(grad + np.roll(grad, 1)))
        clock = omega * np.exp(a*q[0])
        total = kin.sum()+grad.sum()+mat.sum()
        difference = kin.sum()-grad.sum()
        predicted = -a * total - sigma*difference
        assert abs(impulse.sum() - predicted) < 2e-12
        return np.r_[p*inertia_inverse, impulse, clock, difference], total

    def step(y,h):
        k1 = evaluate(y)[0]
        k2 = evaluate(y+h*k1/2)[0]
        k3 = evaluate(y+h*k2/2)[0]
        k4 = evaluate(y+h*k3)[0]
        return y + h/6*(k1+2*k2+2*k3+k4)

    y = np.r_[record, momentum, 0., 0.]
    initial, energy = evaluate(y)
    assert abs(energy - c["prepared_energy"]) < 1e-12
    start_p = momentum.sum()
    t, max_drift = 0., 0.
    while y[-2] < c["clock_angle"]:
        following = step(y,dt)
        if following[-2] >= c["clock_angle"]:
            lo, hi = 0., dt
            for _ in range(36):
                mid = (lo+hi)/2
                if step(y,mid)[-2] < c["clock_angle"]:
                    lo = mid
                else:
                    hi = mid
            last = (lo+hi)/2
            y = step(y,last)
            t += last
            break
        y = following
        t += dt
        max_drift = max(max_drift, abs(evaluate(y)[1]-energy))
        assert t < 3
    dp = y[n:2*n].sum()-start_p
    defect = dp + a*energy*t
    max_drift = max(max_drift, abs(evaluate(y)[1]-energy))
    assert abs(defect+sigma*y[-1]) < 2e-10 and max_drift < 1e-10
    return {"initial_impulse_rate":initial[n:2*n].sum(), "clock_angle":y[-2],
            "elapsed_parameter":t, "total_momentum_change":dp, "affine_residual":defect,
            "integrated_kinetic_minus_elastic":y[-1],"maximum_energy_drift":max_drift}


def compute(cfg):
    all_rows = {}
    for label, sigma in (("shared",0.), ("split",cfg["competitor_sigma"])):
        all_rows[label] = {}
        for prep in ("material","kinetic","elastic"):
            coarse = trial(cfg,sigma,prep,cfg["maximum_step"]*2)
            fine = trial(cfg,sigma,prep,cfg["maximum_step"])
            for key in ("total_momentum_change","elapsed_parameter","integrated_kinetic_minus_elastic"):
                assert abs(coarse[key] - fine[key]) < 4e-11
            all_rows[label][prep] = fine
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = compute(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if parser.parse_args().check:
        previous = json.loads(path.read_bytes())
        for label in data:
            for prep,row in data[label].items():
                assert row.keys() == previous[label][prep].keys()
                for key,val in row.items():
                    np.testing.assert_allclose(val, previous[label][prep][key], rtol=1e-9, atol=4e-12)
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
