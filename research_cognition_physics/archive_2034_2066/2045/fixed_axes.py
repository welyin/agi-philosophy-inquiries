"""Response of the original shell to a fixed or readdressed spectral strain."""
import argparse
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def exact_double_alignment():
    old = runpy.run_path(str(HERE.parent/"2044/check.py"))
    gram, dual, star = old["exact_contact_matrices"]()
    frame = old["bonds"](6, list(old["pairings"](list(range(6)))))
    four = list(old["pairings"](list(range(4))))
    def inserted(a, b):
        sites = [i for i in range(6) if i not in (a, b)]
        added = [[(sites[i], sites[j]) for i, j in pairs]+[(a, b)] for pairs in four]
        return old["inverse"](frame.T@frame) @ frame.T @ old["bonds"](6, added)
    def adjoint(x):
        return dual @ x.T @ gram
    diff = inserted(4, 5) - inserted(0, 1)
    dark = diff @ dual[:2, :2] @ diff.T @ gram[2:, 2:] / F(2)
    def readdress(a, b):
        v = inserted(a, b)
        flip = np.eye(5, dtype=int)-2*v@dual[:2, :2]@v.T@gram[2:, 2:]
        return flip@dark@flip
    def evolve_term(x, y):
        state = np.diag([F(1, 4)]*2+[F(1, 10)]*5)
        for w, b, c in zip((star[0], star[1], star[4]), x, y):
            blocks = [[np.eye(7, dtype=int)-w@adjoint(w), w],
                      [-adjoint(w), np.diag([0, 0]+[1]*5)]]
            state = sum(row[b]@state@adjoint(row[c]) for row in blocks)
        return state
    term = evolve_term((0, 1, 0), (0, 0, 1))-evolve_term((1, 1, 0), (1, 0, 1))
    skew = F(40, 343)*(term-adjoint(term))[2:, 2:]
    p, q = readdress(0, 2), readdress(1, 3)
    return np.trace(q@(p@skew-skew@p))


def calculate():
    old = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823" / old["INPUTS"]["previous_boundary_code"]))
    routes = old["embed_pairs"](spin)
    gates = [old["contact"](routes[j, 5], math.pi/2).reshape(7, 2, 7, 2) for j in (0, 1, 4)]
    start = np.diag([.25]*2 + [.1]*5)

    def evolve_term(x, y):
        rho = start
        for gate, a, b in zip(gates, x, y):
            rho = sum(gate[:, r, :, a] @ rho @ gate[:, r, :, b].conj().T for r in (0, 1))
        return rho

    raw = evolve_term((0, 1, 0), (0, 0, 1)) - evolve_term((1, 1, 0), (1, 0, 1))
    difference = (40j/343)*(raw - raw.conj().T)
    assert np.max(np.abs(difference.real)) < 1e-13
    shape = difference[2:, 2:]
    m2, _, _, _, bright, dark, *_ = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1853/check.py"))["physical_basis"]()
    eye = np.eye(5)
    rest = eye-bright-dark
    for p in [bright, dark, rest]:
        assert abs(np.trace(p@shape)) < 1e-13
    spectral_difference = 2*math.sqrt(m2+1) - 2*math.sqrt(m2+1/1.1**2)
    quarter_time = math.pi/(2*spectral_difference)
    slope_x = -2/(1.1**3*math.sqrt(m2+1/1.1**2))
    def aligned(pair):
        v = routes[pair]
        swap = eye-2*v@v.conj().T
        return swap @ dark @ swap
    p, q = aligned((0, 2)), aligned((1, 3))
    evolved = (eye-(1+1j)*p) @ shape @ (eye-(1-1j)*p)
    exact = exact_double_alignment()
    assert exact == F(-3, 98)
    np.testing.assert_allclose(np.trace(q @ evolved), float(exact), atol=1e-13)
    return dict(quarter_time=round(quarter_time, 9), gap=round(spectral_difference, 10),
                same_axis_population_difference=0, sample_axis_pair_one_based=["1,3","2,4"],
                dark_population_contrast=str(exact),
                magnitude_of_slope=round(abs(slope_x), 10),
                force_contrast_magnitude=round(abs(slope_x*float(exact)), 9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = calculate()
    path = HERE / "fixed_axes_results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == data
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("fixed strain axes of the source shell verified")
