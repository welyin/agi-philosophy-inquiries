"""One photon in a fixed-area cavity: geometry, boundary work, calorimetry and entropy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def levels(aspect, loading_energy):
    return loading_energy * np.sqrt(np.array([4/aspect + aspect, 1/aspect + 4*aspect]) / 5)


def gap(aspect, loading_energy):
    a, b = levels(aspect, loading_energy)
    return b - a


def aspect_for_gap(target, config):
    lo, hi = config["initial_aspect"], config["final_aspect"]
    for _ in range(58):
        middle = (hi + lo) / 2
        if gap(middle, config["loading_photon_energy"]) < target:
            lo = middle
        else:
            hi = middle
    return (lo + hi) / 2


def entropy(p):
    return -(1 - p) * math.log1p(-p) - p * math.log(p)


def contact(p_old, p_bath, energy):
    # Rows label two cavity modes, columns the matching bath two-level ancilla.
    initial = np.outer([1 - p_old, p_old], [1 - p_bath, p_bath])
    end = initial.T
    received = float(energy @ (end.sum(axis=1) - initial.sum(axis=1)))
    bath_gap = energy[1] - energy[0]
    calorimeter = bath_gap * (initial.sum(axis=0)[1] - end.sum(axis=0)[1])
    assert abs(received - calorimeter) < 1e-14
    return received


def one_protocol(config, steps, beta):
    area, delta = config["fixed_transverse_area"], config["loading_photon_energy"]
    before = levels(config["initial_aspect"], delta)
    gap_final = gap(config["final_aspect"], delta)
    p0 = p = 0.5
    heat = work = production = 0.
    for i in range(1, steps + 1):
        r = aspect_for_gap(i * gap_final / steps, config)
        lx, ly = math.sqrt(area * r), math.sqrt(area / r)
        assert abs(lx * ly - area) < 1e-14
        after = levels(r, delta)
        # Check using the physical dimensions in the Maxwell eigenvalue itself.
        coeff = delta * math.sqrt(area / 5)
        geometric = coeff * np.hypot(np.array([2., 1.]) / lx, np.array([1., 2.]) / ly)
        assert np.allclose(after, geometric, rtol=1e-14)
        p_next = 1 / (1 + math.exp(beta * (after[1] - after[0])))
        work += float(np.dot([1 - p, p], after - before))
        heat += contact(p, p_next, after)
        production += p * math.log(p / p_next) + (1 - p) * math.log((1 - p)/(1 - p_next))
        p, before = p_next, after
    delta_u = float(np.dot([1 - p, p], before) - delta)
    delta_s = entropy(p) - entropy(p0)
    assert abs(work + heat - delta_u) < 1e-12
    assert abs(delta_s - beta * heat - production) < 1e-12
    bound = (beta * gap_final) ** 2 / (8 * steps)
    assert 0 < production < bound + 1e-14
    return {key: round(value, 11) for key, value in {
        "work_on_photon": work, "heat_into_photon": heat, "beta_heat": beta * heat,
        "energy_change": delta_u, "entropy_change": delta_s, "entropy_produced": production,
        "entropy_production_upper": bound}.items()}


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    p = cfg["final_high_probability"]
    delta = cfg["loading_photon_energy"]
    beta = math.log((1-p)/p) / gap(cfg["final_aspect"], delta)
    protocols = {str(m): one_protocol(cfg, m, beta) for m in cfg["numbers_of_contacts"]}
    exact_ds = math.log(2) - .75 * math.log(3)
    assert abs(protocols["1"]["entropy_change"] - exact_ds) < 1e-10
    assert math.isclose(protocols["1"]["beta_heat"], -.25 * math.log(3))
    return {"beta_in_inverse_loading_energy_units": round(beta * delta, 11),
            "final_mode_energies_in_loading_units": [round(x / delta, 11) for x in levels(cfg["final_aspect"], delta)],
            "fixed_area": cfg["fixed_transverse_area"], "delta_area": 0,
            "reversible_beta_Q": round(exact_ds, 11), "protocols": protocols}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    path = HERE / "results.json"
    if args.check:
        assert report == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("2645 main", hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12])
