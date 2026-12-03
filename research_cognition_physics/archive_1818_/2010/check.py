"""Route a fixed-charge three-state packet through a single finite dynamical edge."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def charges_and_energy(state):
    low, high, flux, level = state
    return (-flux-sum(low), flux-sum(high), sum(low)+sum(high),
            4*level + flux**2 + 4*high.count(1))


def move(state, order, contact, top):
    low, high, flux, level = state
    low, high = list(low), list(high)
    history = []
    for index in order:
        l, h, flux, level = contact("C", (low[index], high[index], flux, level), top,
                                    lambda b: -top <= b <= top)
        low[index], high[index] = l, h
        result = tuple(low), tuple(high), flux, level
        assert charges_and_energy(result) == charges_and_energy(state)
        history.append((flux, level))
    return result, history


def encode(x):
    return str(x) if isinstance(x, F) else round(float(x), 13)


def calculate(cfg):
    contact = runpy.run_path(str(HERE/cfg["charged_contact"]))["next_state"]
    source = json.loads((HERE/cfg["source_model"]).read_bytes())
    assert F(source["electric_energy_w_per_e_squared"]) == F(1,4)
    top = json.loads((HERE/cfg["thermal_ladder"]).read_bytes())["battery_top"]
    encoded = json.loads((HERE/cfg["encoded_pair"]).read_bytes())
    herald = F(encoded["local_count_outcomes"]["1"]["probability"])
    assert herald == F(3,8) and encoded["local_count_outcomes"]["1"]["schmidt_rank"] == 3
    static = json.loads((HERE/cfg["static_clock"]).read_bytes())
    ratio = 3.0**(1-static["static_clock_ratio"])
    np.testing.assert_allclose(ratio, static["new_thermal_ladder_ratio"], rtol=1e-12)
    order = cfg["scan_order"]
    assert sorted(order) == list(range(3))
    words = list(product((-1,1), repeat=3))
    cases = 0
    for low, high, flux, level in product(words, words, range(-top-1, top+2), range(top+1)):
        state = low, high, flux, level
        after, _ = move(state, order, contact, top)
        back, _ = move(after, reversed(order), contact, top)
        assert back == state and abs(after[2]) <= top+1
        cases += 1
    empty = tuple(cfg["ready_receiver"])
    assert empty == (-1,)*3
    packet = [tuple(1 if i==k else -1 for i in range(3)) for k in range(3)]
    n = cfg["field_before_forward_scan"]
    records = []
    passed = []
    for j in range(top+1):
        tags = []
        for word in packet:
            state = word, empty, n, j
            out, path = move(state, order, contact, top)
            if out[1] == word:
                assert out[0] == empty and out[2:] == (n+2, j-(n+2))
                tags.append("".join("1" if flux==n+2 else "0" for flux,_ in path[:-1]))
            else:
                assert out == state
        assert len(tags) in (0,3)
        if tags:
            passed.append(j)
            records.append(tags)
    assert passed == [2,3,4] and all(q == ["11","01","00"] for q in records)

    def recipe(r):
        raw = sum(r**j for j in passed)/sum(r**j for j in range(top+1))
        return {"packet_transferred": encode(raw), "pair_herald_and_transfer": encode(herald*raw),
                "ideal_pair_herald_transfer_and_inverse_word_click": encode(herald**2*raw)}

    monitors = {}
    for overlap in cfg["pointer_overlaps"]:
        # Use actual flux histories to construct the two newly written quantum pointers.
        indicator = [np.array([1.,0.]), np.array([overlap, np.sqrt(1-overlap**2)])]
        tags = [np.kron(*[indicator[int(x)] for x in record]) for record in records[0]]
        gram = np.array([[np.vdot(a,b).real for b in tags] for a in tags])
        fidelity = gram.sum()/9
        np.testing.assert_allclose(fidelity,(3+4*overlap+2*overlap**2)/9,rtol=1e-14)
        monitors[str(overlap)] = {"conditional_partner_fidelity":encode(fidelity),
                                   "same_inverse_word_click_given_success_and_sector":encode(fidelity*float(herald))}
    coarse = [label[0] for label in records[0]]
    single_read = F(sum(x==y for x in coarse for y in coarse),9)
    assert single_read == F(5,9)
    return {"all_basis_inputs_reversed":cases, "accepted_initial_ladder_levels":passed,
            "post_first_and_second_flux_change_bits_by_colour":records[0],
            "static_fixture":recipe(ratio), "exact_one_third_fixture":recipe(F(1,3)),
            "intermediate_monitor_models":monitors, "one_sharp_snapshot_fidelity":str(single_read)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts = parser.parse_args()
    data = (json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if opts.check:
        if path.read_bytes()!=data:
            raise SystemExit("Dynamic packet transport changed")
    else:
        path.write_bytes(data)
    print("2010", hashlib.sha256(data).hexdigest()[:12])
