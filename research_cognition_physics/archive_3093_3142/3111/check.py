"""Use no small-k fit to predict all transverse lines of a stable electric/magnetic medium."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def response(a, b, f, g, u):
    # One real standing-wave quadrature. D,B are scaled so {D,B}=sqrt(u).
    h = np.eye(6)
    h[2, 2], h[4, 4] = a + f, b + g
    h[0, 2] = h[2, 0] = -math.sqrt(f)
    h[1, 4] = h[4, 1] = -math.sqrt(g)
    bracket = np.zeros_like(h)
    for i, j, value in ((0, 1, math.sqrt(u)), (2, 3, 1), (4, 5, 1)):
        bracket[i, j], bracket[j, i] = value, -value
    assert min(np.linalg.eigvalsh(h)) > 0
    eig = np.linalg.eigvals(bracket @ h)
    assert max(abs(eig.real)) < 1e-10
    measured = sorted(x.imag**2 for x in eig if x.imag > 1e-9)
    A, B = a + f, b + g
    roots = np.sort(np.roots([1, -A-B-u, A*B+u*(a+b), -u*a*b]))
    assert np.allclose(measured, roots, rtol=1e-9, atol=1e-10)
    assert math.isclose(sum(roots), A+B+u, rel_tol=1e-12)
    return roots


def predictions(a, b, f, g, data):
    A, B = a + f, b + g
    x0 = np.array(sorted((0.0, A, B)))
    slopes = [(x-a)*(x-b) / np.prod([x-y for y in x0 if y != x]) for x in x0]
    assert np.isclose(sum(slopes), 1)
    out = []
    for k in data["wave_numbers"]:
        lattice_k = 2 * math.sin(k * data["spacing"] / 2) / data["spacing"]
        u = (data["bare_light_speed"] * lattice_k)**2
        roots = response(a, b, f, g, u)
        out.append({"k": k, "frequencies": np.sqrt(roots).tolist(),
                    "squared_frequency_increments_per_u": ((roots - x0) / u).tolist()})
    return {"rest_frequency_squares_in_order": x0.tolist(), "squared_slopes_per_u": slopes,
            "ratios_to_optical_slope": [s / slopes[0] for s in slopes],
            "static_epsilon_mu": [A/a, B/b], "windows": out}


def run(d):
    a, b = d["bare_electric_frequency_squared"], d["bare_magnetic_frequency_squared"]
    r = d["static_relative_susceptibility"]
    A, B = d["unmatched_equal_slope_example_dressed_squares"]
    x = math.sqrt(A*A-A*B+B*B)
    aa, bb = (A+B-x)/3, (A+B+x)/3
    cases = {
        "static_impedance_matched": predictions(a, b, r*a, r*b, d),
        "three_equal_long_wave_slopes": predictions(aa, bb, A-aa, B-bb, d),
    }
    assert np.allclose(cases["static_impedance_matched"]["ratios_to_optical_slope"], [1, .25, 1])
    assert np.allclose(cases["three_equal_long_wave_slopes"]["squared_slopes_per_u"], [1/3]*3)
    cases["bare_squares_for_second_material"] = [aa, bb]
    return cases

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
