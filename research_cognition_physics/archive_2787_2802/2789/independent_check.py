"""Verify support, cold-event eigenvalue sums and finite-battery edge behavior."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def inspect():
    old = json.loads((HERE.parent / "2787" / "results.json").read_text(encoding="utf8"))
    labels = list(itertools.product(range(3), range(2), range(2)))
    energies = np.array([(0, 5, 13)[r] + 5*i + 8*j for r,i,j in labels])
    bad = np.array([j == 1 for _,_,j in labels])
    size = len(bad)
    # A genuinely coherent X unitary. Eliminate the work ladder only at the output.
    indices = np.arange(size)
    u = np.exp(2j * np.pi * indices[:, None] * indices / size) / np.sqrt(size)
    final_stock = 26 + energies[None, :] - energies[:, None]
    assert final_stock.min() == 0 and final_stock.max() == 52
    kraus = [u * (final_stock == k) for k in np.unique(final_stock)]
    identity = np.eye(size)
    for result in (sum(k.conj().T @ k for k in kraus), sum(k @ k.conj().T for k in kraus)):
        np.testing.assert_allclose(result, identity, atol=2e-14)
    rows = {}
    for name, trial in old["cases"].items():
        p, s = trial["low_probe_excited"], trial["high_probe_excited"]
        probs = np.array([trial["R_initial"][r] * (p if i else 1-p) * (s if j else 1-s)
                          for r,i,j in labels])
        probs /= probs.sum()
        # Exhaust all 924 possible six-label failure sets; no assumption about order by energy.
        tail = min(sum(probs[k] for k in idx) for idx in itertools.combinations(range(size), 6))
        source_order = np.argsort(probs)
        dest_order = np.r_[np.flatnonzero(bad), np.flatnonzero(~bad)]
        out = np.zeros(size)
        out[dest_order] = probs[source_order]
        assert abs(out[bad].sum() - tail) < 1e-13
        stock = final_stock[dest_order, source_order]
        assert np.all(energies[source_order] + 26 == energies[dest_order] + stock)
        # Same energy-preserving physical permutation, two different initial inventories.
        def apply_edge(j, k):
            if j == 1 and k + 8 <= 52:
                return 0, k + 8
            if j == 0 and k >= 8:
                return 1, k - 8
            return j, k
        assert all(apply_edge(*apply_edge(j,k)) == (j,k)
                   for j,k in itertools.product(range(2),range(53)))
        assert [apply_edge(j,26)[0] for j in range(2)] == [1,0]
        assert [apply_edge(j,0) for j in range(2)] == [(0,0),(0,8)]
        entropy = -s*math.log(s) - (1-s)*math.log(1-s)
        rows[name] = {"attainable_all_shot_failure": float(tail),
                      "mean_stock_energy_gain_empty_edge": 3.2*s,
                      "stock_entropy_from_pure_edge": entropy}
    return {"round":2789, "center_payout_range":[0,52],
            "coherent_lift_is_trace_preserving_and_unital":True,"cases":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    values = inspect()
    path = HERE / "independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        prior = json.loads(path.read_text(encoding="utf8"))
        assert prior.keys() == values.keys()
        for case, record in values["cases"].items():
            np.testing.assert_allclose(list(record.values()),list(prior["cases"][case].values()),rtol=2e-12)
        assert prior["center_payout_range"] == values["center_payout_range"]
        assert prior["coherent_lift_is_trace_preserving_and_unital"] is True
    print("2789: full quantum lift, 924 failure sets and a reversible battery-edge counterexample")
