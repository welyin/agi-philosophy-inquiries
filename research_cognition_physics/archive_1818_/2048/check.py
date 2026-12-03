"""Repeated use of a fixed finite energy inventory on the native spin shell."""
import argparse
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def six_probability(n, total):
    return F(5*total, 2*(n+1)+3*total)


def best_inventory(n):
    # Find adjacent inventories whose mean output on the two input energies straddles 1/2.
    low, high = 0, n
    while high-low > 1:
        mid = (low+high)//2
        if six_probability(n, mid)+six_probability(n, mid+1) < 1:
            low = mid
        else:
            high = mid
    a, b, c = [six_probability(n, low+j) for j in range(3)]
    prob_high = (1-a-b)/(c-a)
    assert 0 <= prob_high <= 1
    p4, p6 = a+(b-a)*prob_high, b+(c-b)*prob_high
    assert p4+p6 == 1
    return low, prob_high, p6-p4


def certify_support(n, k):
    # Supporting line of the lower convex hull, integer/rational throughout.
    a, b, c = [six_probability(n, k+i) for i in range(3)]
    slope = (c-b)/(b-a)
    assert slope > 0
    for i in range(n+1):
        x, y = six_probability(n, i), six_probability(n, i+1)
        assert y >= b+slope*(x-a)


def check_contacts():
    algebra = runpy.run_path(str(HERE/CFG["contact_algebra"]))
    gram, dual, ports = algebra["exact_contact_matrices"]()
    add = np.zeros((5, 5), dtype=object)
    for j in CFG["three_addresses_zero_based"]:
        w = ports[j]
        p = (w @ dual @ w.T @ gram)[2:, 2:]
        add += p
    g6 = gram[2:, 2:]
    pd = algebra["positive_leading_minors"]
    assert pd(g6 @ add) and pd(g6 @ (3*np.eye(5, dtype=int)-add))
    # Test the spectral address reconstruction on the original physical spin matrices.
    native = runpy.run_path(str(HERE/CFG["contact_code"]))
    routes = native["embed_pairs"](runpy.run_path(str(HERE/CFG["spin_code"])))
    active = np.zeros((14, 14), complex)
    for j in CFG["three_addresses_zero_based"]:
        u = native["contact"](routes[j, CFG["common_leg_zero_based"]], math.pi/2)
        np.testing.assert_allclose(np.linalg.matrix_power(u, 4), np.eye(14), atol=1e-13)
        t = (u.conj().T-u)/(2j)
        active += t@t
    eig, vec = np.linalg.eigh(active)
    for mask, diagonal in [(eig > 3-1e-10, [0, 1]*2+[0, 0]*5),
                           ((eig > 1e-10) & (eig < 3-1e-10), [0, 0]*2+[1, 0]*5)]:
        np.testing.assert_allclose(vec[:, mask]@vec[:, mask].conj().T, np.diag(diagonal), atol=1e-12)
    return [round(float(x), 9) for x in eig if 1e-10 < x < 3-1e-10]


def run():
    spectra = check_contacts()
    for n in range(1, 27):
        words = [sum(bits) for bits in itertools.product((0, 1), repeat=n)] if n <= 7 else []
        for total in range(n+2):
            dim4 = 2*(math.comb(n, total) if total <= n else 0)
            dim6 = 5*(math.comb(n, total-1) if total else 0)
            if words:
                assert (dim4, dim6) == (2*words.count(total), 5*words.count(total-1))
            assert six_probability(n, total) == F(dim6, dim4+dim6)
    rows = []
    for n in CFG["sample_sizes"]:
        k, r, gap = best_inventory(n)
        certify_support(n, k)
        rows.append(dict(slots=n, lower_loaded=k, high_probability=str(r),
                         worst_limiting_half_trace_distance=str(gap/2),
                         lower_output_six=str((1-gap)/2), upper_output_six=str((1+gap)/2)))
    threshold = F(CFG["tolerance"])
    first = next(n for n in range(1, max(CFG["sample_sizes"])+1) if best_inventory(n)[2]/2 < threshold)
    assert first == 612 and all(best_inventory(n)[2]/2 > threshold for n in range(1, first))
    for m in range(1, 101):
        k, r, gap = best_inventory(7*m-1)
        assert (k, r, gap/2) == (2*m-1, F(1, 2)+F(3, 40*m), F(7, 80*m))
    # Choose one of the admitted fixed total energies as an unconditioned readout challenge.
    n, total = 6, 2
    p = six_probability(n, total)
    return dict(six_leg_spectrum_of_three_routes=spectra, stationary_inventory_tests=rows,
                first_limiting_inventory_below_one_per_mille=first,
                holdout=dict(slots=n, total=total, shell_six=str(p),
                             one_cell_given_four=str(F(total, n)),
                             one_cell_given_six=str(F(total-1, n)),
                             covariance_shell_cell=str(-p*(1-p)/n)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == data
    else:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    print("2048 finite inventory, exact addressing and optimal uncertainty verified")
