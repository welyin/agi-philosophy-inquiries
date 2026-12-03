"""A Gauss-constrained rebirth contact, capacitor and returned travelling buffer."""

import argparse
from fractions import Fraction
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SIGNS = (-1, 1)
BITS = list(product(SIGNS, repeat=3))  # fixed boundary charge, C sign, A' sign
TOP = 4
BUFFER = 3


def f(x):
    return round(float(x), 12) + 0.


def inventory(lam):
    result = {}
    for b, s, a in BITS:
        ps = Fraction(2 if s == 1 else 1, 3)
        pa = Fraction(1 if a == 1 else 3, 4)
        result[b, s, a] = ps * pa / 2 + lam * b * s * a
    assert min(result.values()) >= 0 and sum(result.values()) == 1
    return result


def marginal(source, axes):
    out = {}
    for key, prob in source.items():
        key = tuple(key[i] for i in axes)
        out[key] = out.get(key, 0) + prob
    return out


def original_contact():
    old = HERE.parent / "2006"
    builder = runpy.run_path(str(old / "check.py"))["build_contact"]
    return builder(json.loads((old / "inputs.json").read_bytes()))


def gate(b, s, a, j, contact):
    # Bring B_{-s} from the other end into the neutral C,B dock.
    flux = b + s
    k = BUFFER + flux**2 - b**2
    assert 0 <= k <= 6 and flux - b == s
    idx = 4 * int(s == -1) + 2 * int(a == -1) + int(-s == -1)
    out = int(np.argmax(abs(contact[:, idx])))
    assert np.isclose(contact[out, idx], 1)
    ns = 1 if out < 4 else -1
    na = 1 if (out // 2) % 2 == 0 else -1
    assert (1 if out % 2 == 0 else -1) == -ns
    # The gathered active word can swap only with a resonant work/buffer partner.
    step = ((b+s)**2 - (b+ns)**2) // 4
    if 0 <= j+step <= TOP:
        nj, nk = j+step, k-4*step
    else:
        ns, na, nj, nk = s, a, j, k
    assert 0 <= nk <= 6
    assert s+a == ns+na and 4*j+k == 4*nj+nk
    # Carry the real B back to its initial site; the buffer must be reset.
    nf = b+ns
    assert nk + b**2 - nf**2 == BUFFER
    assert flux**2+4*j == nf**2+4*nj and nf-b == ns
    return b, ns, na, nj


def measure(source, weights, contact):
    comp = {key: 0. for key in ("rise", "fall", "minus", "zero", "plus", "cross")}
    for (b,s,a), p in source.items():
        comp["cross"] += float(p)*a*((b+s)**2-2)
        for j, prob in enumerate(weights):
            _, ns, _, nj = gate(b,s,a,j,contact)
            pr = float(p)*prob
            comp["rise"] += pr*(ns>s)
            comp["fall"] += pr*(ns<s)
            comp[["minus", "zero", "plus"][nj-j+1]] += pr
    comp["current"] = comp["rise"] - comp["fall"]
    comp["sum"] = comp["rise"] + comp["fall"]
    return comp


def calculate():
    contact = original_contact()
    configs = list(product(SIGNS, SIGNS, SIGNS, range(TOP+1)))
    ends = [gate(*start, contact) for start in configs]
    assert len(ends) == len(set(ends)) == 40
    assert [gate(*end, contact) for end in ends] == configs
    root = HERE.parent / "2007"
    assert json.loads((root / "inputs.json").read_bytes())["battery_top"] == TOP
    r = json.loads((root / "results.json").read_bytes())["new_thermal_ladder_ratio"]
    sources = [inventory(lam) for lam in (Fraction(-1,24), 0, Fraction(1,24))]
    for axes in combinations(range(3), 2):
        assert marginal(sources[0], axes) == marginal(sources[1], axes) == marginal(sources[2], axes)
    energy = [sum(p*(b+s)**2 for (b,s,a),p in source.items()) for source in sources]
    assert energy == [2,2,2]
    output = {}
    for name, weights in (("ground", [1,0,0,0,0]),
                          ("old_ladder", [r**j for j in range(TOP+1)])):
        weights = np.array(weights, dtype=float)/sum(weights)
        h, u = sum(weights[:-1]), sum(weights[1:])
        rows = [measure(source, weights, contact) for source in sources]
        for row in rows:
            np.testing.assert_allclose(row["current"], -5*(h+u)/24+(h-u)*row["cross"]/8)
        for key in ("sum","minus","zero","plus"):
            np.testing.assert_allclose([row[key] for row in rows], rows[1][key])
        output[name] = {"accept_release_pay": [f(h),f(u)],
                        "heldout_current_gap": f(rows[2]["current"]-rows[0]["current"]),
                        "minus_zero_plus_lambda": [{k:f(v) for k,v in row.items()} for row in rows]}
    # Active Gibbs rows in each boundary sector, with arbitrary sector weights.
    weights = np.array([r**j for j in range(TOP+1)])
    weights /= sum(weights)
    ratios = {}
    for b in SIGNS:
        sector = {(b,s,-s): r**(((b+s)**2)/4) for s in SIGNS}
        norm = sum(sector.values())
        sector = {key:p/norm for key,p in sector.items()}
        rates = measure(sector,weights,contact)
        assert abs(rates["current"]) < 2e-15
        ratios[str(b)] = f(sector[b,1,-1]/sector[b,-1,1])
    return {"basis_columns_and_inverses":len(configs),
            "old_r":r, "permitted_lambda": ["-1/24","1/24"],
            "all_boundary_C_A_pairwise_marginals_equal":True,
            "cross_A_times_field_energy_minus_two_in_kappa": ["-2/3","0","2/3"],
            "bare_field_energy_prob_zero_four_kappa": [.5,.5],
            "fixed_boundary_active_stationary_plus_minus_odds":ratios,
            "meter_preparations":output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, ensure_ascii=False)+"\n").encode("utf-8")
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2008 independent results differ")
    else:
        path.write_bytes(data)
    print("2008 independent", hashlib.sha256(data).hexdigest()[:12])
