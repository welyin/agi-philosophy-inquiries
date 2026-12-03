"""Return four named packets, then propagate their physical collision kernel."""
from fractions import Fraction as F
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def load(name, path):
    spec = spec_from_file_location(name, HERE / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def return_receipts(pulse):
    rows = []
    for sign, incoming in product((-1, 1), (0, 1)):
        parent, child, stored, packet = pulse((sign, 0, 0, incoming))
        assert (parent, child, stored, packet) == (sign, sign * (-1)**incoming, incoming, 0)
        paid_page = stored
        stored, packet = packet, stored
        received_page = packet
        assert (stored, packet, paid_page, received_page) == (0, incoming, incoming, incoming)
        rows.append([sign, incoming, child, paid_page, received_page])
    return rows


def numer(x):
    return float(format(float(x), ".12g"))


def main():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    births = load("r2104_birth", cfg["birth_gate"])
    flux = load("r2095_flux", cfg["physical_kernel"])
    old = json.loads((HERE / cfg["quartet_data"]).read_bytes())
    setup = json.loads((HERE / cfg["physical_settings"]).read_bytes())
    assert (setup["packet_count"], setup["charges"], setup["low_kinetic"],
            setup["tagged_kinetic"], setup["stop_gap"], setup["spacing"],
            setup["contact_exchange"]) == (4, [1, 1], .75, 3.25, 2.5, 2, 1)
    output = {"receipt_rows_parent_input_child_paid_returned": return_receipts(births.pulse)}
    untouched = {}
    for key, recipe in old.items():
        b = F(recipe["balanced_quartet_fraction"])
        untouched[key] = {"balanced": str(b), "reassign_joint": str(b),
                          "fresh_joint": str(b*b), "reassign_disagreement": "0",
                          "fresh_disagreement": str(2*b*(1-b))}
    output["no_collisions"] = untouched

    states = [(bits, tags) for bits in product(range(2), repeat=2)
              for tags in product(range(3), repeat=4)
              if [bits[i]+tags.count(i+1) for i in (0, 1)] == setup["charges"]]
    high = [sum(tag != 0 for tag in tags) for _, tags in states]
    classes = [[i for i, value in enumerate(high) if value == h] for h in (0, 1, 2)]
    sizes = [len(group) for group in classes]
    assert sizes == [1, 8, 12]
    kernel = flux.transition(states)
    rows = []
    for group in classes:
        distinct = {tuple(sum(kernel[i,j] for j in dest) for dest in classes) for i in group}
        assert len(distinct) == 1
        rows.append(distinct.pop())
    k = np.array(rows, dtype=object)
    for i, j in product(range(3), repeat=2):
        assert sizes[i]*k[i,j] == sizes[j]*k[j,i]
    assert k[0,2] == k[2,0] == 0
    stationary = [F(n,21) for n in sizes]
    b = stationary[2]
    assert str(b) == untouched["fixed_kinetic_offsets"]["balanced"]
    tr = sum(k[i,i] for i in range(3))-1
    det = k[0,0]*(k[1,1]*k[2,2]-k[1,2]*k[2,1])-k[0,1]*k[1,0]*k[2,2]
    assert tr*tr > 4*det > 0 and 0 < tr < 2 and 1-tr+det > 0
    diff = math.sqrt(float(tr*tr-4*det))
    output["three_class_kernel"] = [[str(x) for x in row] for row in rows]
    output["two_decaying_roots"] = {"sum": str(tr), "product": str(det),
        "values": [numer((float(tr)+diff)/2), numer((float(tr)-diff)/2)]}
    joint = {}
    cond = np.array([F(0), F(0), F(1)], dtype=object)
    compressed = np.array([[F(int(i==j)) for j in range(3)] for i in range(3)], dtype=object)
    visible_tv = []
    centers = np.array([F(int(h == 2)) for h in high], dtype=object)
    covariances = []
    for m in range(max(cfg["lags"])+1):
        p = b*cond[2]
        visible_tv.append(max(sum(abs(x-y) for x,y in zip(row,stationary))/2
                              for row in compressed))
        covariance = p-b*b
        assert covariance > 0
        if m >= 2:
            assert covariance == tr*covariances[-1]-det*covariances[-2]
        covariances.append(covariance)
        if m <= 4:
            assert all(centers[i] == cond[h] for i,h in enumerate(high))
            centers = kernel @ centers
        if m in cfg["lags"]:
            joint[str(m)] = {"both_balanced": numer(p), "covariance": numer(covariance),
                             "TV_from_two_fresh_flags": numer(2*covariance)}
        cond = k @ cond
        compressed = compressed @ k
    output["physical_collision_lags"] = joint
    block = cfg["block_steps"]
    upper = F(cfg["block_tv_upper"])
    assert block == 16 and flux.contract_16(kernel) <= upper < 1
    target = F(cfg["whole_tree_tv_target"])
    budgets = {}
    for depth in cfg["depth_examples"]:
        groups = (4**depth-1)//3
        blocks = 0
        while (groups-1)*upper**blocks > target:
            blocks += 1
        rounds = block*blocks
        limited = next(m for m,delta in enumerate(visible_tv) if (groups-1)*delta <= target)
        budgets[str(depth)] = {"families": groups, "new_child_blanks": 4*groups,
            "collisions_per_gap": rounds, "total_collisions": rounds*(groups-1),
            "joint_TV_union_bound": numer((groups-1)*upper**blocks),
            "child_records_only_collisions_per_gap": limited,
            "child_records_only_joint_TV_union_bound": numer((groups-1)*visible_tv[limited])}
    output["finite_tree_budgets"] = budgets
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(main(), indent=2) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2105 named packet return and family mixing", hashlib.sha256(raw).hexdigest()[:12])
