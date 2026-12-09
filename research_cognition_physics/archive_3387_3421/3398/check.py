"""Tagged matter phase controls on a finite Haar cube. No Monte Carlo sampling."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
spec = importlib.util.spec_from_file_location("cube3389", HERE / CFG["cycle_code"])
cube = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cube)


def cube_polynomial(k, grid):
    # Determinant divided by its zero Fourier coefficient is 1 - s.
    match, cycles = cube.enumerate_cube()
    base = sum(m * (-k*k)**j for j, m in enumerate(match))
    factors = np.array([2*k**4*(1-4*k*k+2*k**4), 2*k**6, 2*k**6*(1-k*k),
                        2*k**8, -4*k**8]) / base
    axis = np.arange(grid)
    ca = np.cos(2*np.pi*axis/grid)
    sa = np.sin(2*np.pi*axis/grid)
    mesh = np.ix_(*[axis]*4)
    values = np.empty((grid,)*5)
    observable = np.empty_like(values)
    for a in axis:
        phases = [a, *mesh]
        total = sum(phases) % grid
        faces = [ca[q] for q in phases] + [ca[total]]
        f = sum(faces)
        opposite = sum(faces[j]*faces[j+1] for j in (0, 2, 4))
        trace = factors[0]*f + factors[4]*opposite
        for length, rem, bits in cycles:
            index = 1+rem if length == 6 else 3
            trace += factors[index]*ca[sum(q for q, take in zip(phases, bits) if take) % grid]
        values[a] = trace
        observable[a] = -sa[total]  # top face outward, sum of all six outward angles is zero
    return values, observable, factors, cycles


def calculate(grid):
    s, obs, coeff, cycles = cube_polynomial(CFG["kappa"], grid)
    rows = []
    ch = math.cosh(CFG["strip_width"])
    cycle_count = [sum(c[0] == 6 and c[1] == j for c in cycles) for j in (0, 1)]
    bound = abs(coeff) @ np.array([4+2*ch, cycle_count[0]*ch, cycle_count[1]*ch,
                                   6*ch, 3*ch**2])
    for n in CFG["flavors"]:
        weight = np.exp(-n*np.log1p(-s))
        z = float(weight.mean())
        for drive in CFG["controls"]:
            # For a bottom circulation each side gets theta/4, the lower z face gets -theta.
            shifts = [int(grid*d/12) for d in drive["twelfths"]]
            assert np.array_equal(np.array(shifts)*12, grid*np.array(drive["twelfths"]))
            moved = np.roll(s, tuple(-j for j in shifts), axis=tuple(range(5)))
            ratio_increment = (moved-s)/(1-moved)
            changed = float(np.mean(weight*ratio_increment)/z)
            response = float(np.mean(weight*ratio_increment*obs)/z/(1+changed))
            second = float(np.mean(weight*(1+ratio_increment)*obs**2)/z/(1+changed))
            strip_error = 10*math.exp(-n*math.log1p(-bound))/math.expm1(CFG["strip_width"]*grid)
            den = z*(1+changed)
            absolute_error = (1+ch)*strip_error/(den-strip_error) if den > strip_error else None
            rows.append({"flavors":n, "drive":drive["label"], "top_sine":response,
                         "free_energy_cost":-math.log1p(changed), "conditional_second_moment":second,
                         "normalized_partition":den, "analytic_quadrature_error":absolute_error})
    return rows


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    if isinstance(a, str) or a is None:
        return a == b
    return math.isclose(a, b, rel_tol=2e-8, abs_tol=3e-17)


if __name__ == "__main__":
    record = {str(g): calculate(g) for g in CFG["grids"]}
    dest = HERE / "results.json"
    if "--check" in sys.argv:
        assert matches(record, json.loads(dest.read_text(encoding="utf8")))
        print("Tagged phase, unbiased upper face and finite free energy verified.")
    else:
        dest.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
