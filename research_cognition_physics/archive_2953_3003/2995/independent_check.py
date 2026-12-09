"""Site-major fermionic representation, finite Gibbs force and positive winding bound."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def parity_between(bits, i, j):
    left, right = sorted((i, j))
    intermediate = ((1 << right)-1) ^ ((1 << (left+1))-1)
    return (-1)**((bits & intermediate).bit_count())


def fermion_operators(size, pair_cost, chi):
    signs = [1, -1, 0]
    xs = list(itertools.product(range(size), repeat=3))
    states = [sum(1 << (3*x+c) for c, x in enumerate(xyz)) for xyz in xs]
    index = {s: i for i, s in enumerate(states)}
    h = np.zeros((len(states), len(states)), complex)
    deriv = np.zeros_like(h)
    for i, (s, xyz) in enumerate(zip(states, xs)):
        h[i,i] = pair_cost*sum(x != y for x, y in itertools.combinations(xyz, 2))
        for c, x in enumerate(xyz):
            y = (x+1) % size
            b0, b1 = 3*x+c, 3*y+c
            j = index[s ^ (1 << b0) ^ (1 << b1)]
            twist = signs[c] if x == size-1 else 0
            val = -parity_between(s, b0, b1)*np.exp(1j*twist*chi)
            h[j,i] += val
            h[i,j] += val.conjugate()
            deriv[j,i] += 1j*twist*val
            deriv[i,j] += (1j*twist*val).conjugate()
    return h, deriv


def thermal(h, deriv, temp):
    vals, vecs = np.linalg.eigh(h)
    w = np.exp(-(vals-vals[0])/temp)
    f = vals[0] - temp*np.log(sum(w))
    mean_force = -np.dot(w/sum(w), np.einsum("ij,ij->j", vecs.conj(), deriv @ vecs).real)
    energy = np.dot(w/sum(w), vals)
    return float(f), float(mean_force), float(energy), float(vals[0])


def integral(size, beta, pair_cost):
    rate = 2*pair_cost
    arg = beta*rate
    def moment(m):
        p = 1-math.exp(-arg)*sum(arg**j/math.factorial(j) for j in range(m+1))
        return math.factorial(m)*p/rate**(m+1)
    return (beta*moment(size-2)-moment(size-1))/math.factorial(size-2)


def winding_cases(size, u, chi, temp):
    h0, d0 = fermion_operators(size, u, 0.)
    h1, d1 = fermion_operators(size, u, chi)
    f0, q0, mean0, emin0 = thermal(h0, d0, temp)
    f1, q1, mean1, emin1 = thermal(h1, d1, temp)
    assert abs(q0) < 1e-11
    around = []
    for off in (-1e-5, 1e-5):
        hoff, doff = fermion_operators(size, u, chi+off)
        around.append(thermal(hoff, doff, temp)[0])
    assert abs(q1+(around[1]-around[0])/(2e-5)) < 1e-8
    z0 = math.exp(-f0/temp)
    zloss = 2*size*integral(size, 1/temp, u)*2*(1-math.cos(chi))
    assert zloss > 0 and zloss/z0 < 1
    floor = -temp*math.log1p(-zloss/z0)
    deltaf = f1-f0
    assert deltaf+1e-12 >= floor
    return {"free_energy_cost": deltaf, "force_at_target": q1, "ground_energy_change": emin1-emin0,
            "integrated_heat_input": mean1-mean0-deltaf, "positive_winding_work_floor": floor,
            "work_minus_strict_lower_bound": deltaf-floor}


def compute():
    rows = {}
    for size, u, chi, temp in itertools.product((3,4), (8.,12.), (np.pi/3,np.pi/2), (.1,.5)):
        label = f"L{size}_U{u:g}_chi{round(chi/np.pi*180)}deg_T{temp:g}"
        rows[label] = winding_cases(size, u, chi, temp)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flag = parser.add_mutually_exclusive_group(required=True)
    flag.add_argument("--write", action="store_true")
    flag.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE/"independent_results.json"
    values = compute()
    if args.write:
        with path.open("x", encoding="utf-8") as out:
            json.dump(values, out, indent=2, allow_nan=False)
            out.write("\n")
    else:
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert values.keys() == saved.keys()
        for label, row in values.items():
            assert row.keys() == saved[label].keys()
            for field, current in row.items():
                np.testing.assert_allclose(current, saved[label][field], atol=1e-10, rtol=1e-9)
        print("2995 independent: 16 canonical filled-color ring settings and positive winding bounds passed")
