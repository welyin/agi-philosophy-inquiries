"""Run the registered seed encoder and follow local charge, flux and energy on its tree."""

import argparse
import hashlib
import importlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEEDS = ROOT / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"


def check_encoder(config):
    sys.path.insert(0, str(SEEDS))
    try:
        encoder = importlib.import_module(Path(config["source_program"]).stem).ENCODE
    finally:
        sys.path.pop(0)
    states = {s: np.array([1, 1j*s])/np.sqrt(2) for s in (-1, 1)}
    for s, v in states.items():
        assert np.allclose(encoder @ v, np.kron(v, states[-s]), atol=1e-14, rtol=0)
    return {p: [(l, r) for l, r in itertools.product((0, 1), repeat=2) if p == l-r]
            for p in (0, 1)}


def follow_tree(depth, root_sign, config):
    data = config["additional_matter_dictionary"]
    masses = [data[t]["pinned_energy"] for t in ("N", "C")]
    link_cost = config["electric_energy_per_flux_squared"]
    leaves = [(0, 0, root_sign)]
    divergence = [0]
    edges = []
    work = 0
    for _ in range(depth):
        children = []
        for left_site, parent, sign in leaves:
            right_site = len(divergence)
            left, right = 1, 1-parent
            field = right*sign
            assert parent*sign == left*sign - right*sign
            assert (left+right-parent) % 2 == 0
            divergence[left_site] += field
            divergence.append(-field)
            edges.append(field)
            work += masses[left]+masses[right]-masses[parent]+link_cost*field**2
            children.extend(((left_site, left, sign), (right_site, right, -sign)))
        leaves = children
        assert all(divergence[site] == role*sign for site, role, sign in leaves)
    charged = sum(role for _, role, _ in leaves)
    expected = 2*(2**depth-(-1)**depth)//3
    assert charged == expected
    assert sum(role*sign for _, role, sign in leaves) == 0
    assert sum(e**2 for e in edges)*2 == charged
    assert work == sum(masses[role] for _, role, _ in leaves)-masses[0]+link_cost*charged/2
    return {"depth": depth, "neutral": len(leaves)-charged, "charged": charged,
            "nonzero_links": charged//2, "net_work": work}


def calculate():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rules = check_encoder(config)
    assert rules == {0: [(0, 0), (1, 1)], 1: [(1, 0)]}
    rows = []
    for depth in range(config["maximum_test_depth"]+1):
        result = follow_tree(depth, 1, config)
        assert result == follow_tree(depth, -1, config)
        rows.append(result)
    # With a nonzero initial link the charge sign matters for the work price.
    scale = config["electric_energy_per_flux_squared"]
    prices = [5 + scale*((2+s)**2-2**2) for s in (-1, 1)]
    assert prices == [3.5, 7.5]
    return {"allowed_charge_digits_left_right": {str(p): pairs for p, pairs in rules.items()},
            "neutral_root_recursion": rows, "background_two_pair_creation_work_minus_plus": prices}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    wire = json.dumps(calculate(), indent=2) + "\n"
    output = HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(wire) == json.loads(output.read_text(encoding="utf8"))
    else:
        output.write_text(wire, encoding="utf8")
    print("1915 main", hashlib.sha256(wire.encode()).hexdigest()[:12])
