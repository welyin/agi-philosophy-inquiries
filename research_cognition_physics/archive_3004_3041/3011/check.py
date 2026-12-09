"""Energy transport between actual exchange gaps, including an unresolved triplet."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def scalar_gaps(left, right):
    # m=+1/2, basis enumerates the location of the single down spin.
    terms = []
    for partner in (1, 2):
        swap = np.eye(3)
        swap[[0, partner]] = swap[[partner, 0]]
        terms.append(swap / 2 - np.eye(3) / 4)
    levels = np.linalg.eigvalsh(left * terms[0] + right * terms[1])
    return levels[1:] - levels[0]


def full_swap(n, energies, rate):
    m = np.arange(1, n)
    links = rate * np.sqrt(m * (n - m)) / 2
    h = np.diag(energies) + np.diag(links, 1) + np.diag(links, -1)
    e, u = np.linalg.eigh(h)
    t = np.pi / rate
    transfer = abs(np.dot(u[-1] * u[0].conj(), np.exp(-1j * e * t)))**2
    loss = max(0.0, 1.0 - transfer)
    assert abs(energies[0] - energies[-1]) <= (e[-1] - e[0]) * math.sqrt(loss) + 1e-12
    return float(transfer), float(e[-1] - e[0])


def observables(cfg):
    bank = json.loads((HERE / cfg["direct_converter"]).read_bytes())
    source = json.loads((HERE / cfg["support"]).read_bytes())
    assert bank["reservoir_maximum_number"] >= 4 and bank["reservoir_step"] == .125
    assert cfg["mean_bond_slope"] == source["force_slope"]
    width = cfg["energy_bandwidth_per_converter"]
    epsilon = cfg["max_full_transfer_failure"]
    err = width * math.sqrt(epsilon) + cfg["max_end_loading_imbalance"]
    clockerr = cfg["max_clock_energy_error"]
    points = []
    for q in cfg["positions"]:
        c = 1 + q * cfg["mean_bond_slope"]
        delta = q * cfg["differential_bond_slope"]
        a, d = scalar_gaps(c + delta, c - delta)
        np.testing.assert_allclose([a, d], [np.hypot(c, np.sqrt(3) * delta), c + a/2])
        w = (d - a) / 4
        b = a - w
        pred = 7 * a / 8
        remainder = 3 * delta**2 / (8 * c) + 2 * err + 7 * clockerr / 8
        assert abs(b-pred) <= remainder
        # Two distinct constructions: the old relay and the new selective four-step bank transition.
        rate = cfg["orbital_exchange_angular_rate"]
        direct = full_swap(3, [a, a, b+w], rate)
        new = full_swap(2, [d, a+4*w], rate)
        hidden = b + cfg["dark_triplet_strain"] * q
        competitor = full_swap(3, [a, a, hidden+w], rate)
        for prob, span in (direct, new):
            assert prob >= 1 - epsilon and span < width
        assert competitor[0] < 1 - epsilon and competitor[1] < width
        points.append({"q":q,"a":a,"d":d,"bank_step":w,"triplet_gap":b,"pred":pred,
                       "worst_energy_halfwidth":remainder,"dark_mean_triplet_gap":(b + 2*hidden)/3,
                       "ordinary_full_transfers":[direct[0],new[0]],"dark_rotated_transfer":competitor[0]})
    p0, p1 = cfg["initial_triplet_probabilities"]
    delta_p = p1 - p0
    def work(key):
        return -delta_p * (points[1][key] - points[0][key])
    error = delta_p * sum(pt["worst_energy_halfwidth"] for pt in points)
    assert abs(work("pred") - work("triplet_gap")) <= error
    assert abs(work("pred") - work("dark_mean_triplet_gap")) > 2 * (error + cfg["phase_independent_work_readout_halfwidth"])
    failure = cfg["simultaneous_failure_probability"] / cfg["number_of_transfer_certificates"]
    n = math.ceil(math.log(failure)/math.log1p(-epsilon))
    return {"stations":points,"transfer_energy_bound":err,"predicted_work":work("pred"),
            "generated_work":work("triplet_gap"),"perturbed_work":work("dark_mean_triplet_gap"),
            "predicted_work_halfwidth":error,"runs_per_setting_if_zero_failures":n}


def check(a, b):
    if isinstance(a, dict):
        assert set(a)==set(b)
        for k in a:
            check(a[k],b[k])
    elif isinstance(a, list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=2e-10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--write",action="store_true")
    args = ap.parse_args()
    r = observables(json.loads((HERE/"inputs.json").read_bytes()))
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as f:
            f.write(json.dumps(r,indent=2,allow_nan=False)+"\n")
    else:
        check(r,json.loads((HERE/"results.json").read_bytes()))
        print("3011: exchange constraints, source rank, thermal work and dark-direction control verified")
