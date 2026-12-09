"""Independent elimination of the two terrestrial charges using only original Z and N rows."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ELEMENTS = ((0.44384, 0.55480), (0.45961, 0.54147), (0.48181, 0.51887))
RB_MASS = (84.9117897379, 86.9091805310)


def determinant(x, y):
    return x[0] * y[1] - x[1] * y[0]


def minus(x, y):
    return (x[0] - y[0], x[1] - y[1])


def calculate():
    target = minus((37 / RB_MASS[0], 48 / RB_MASS[0]), (37 / RB_MASS[1], 50 / RB_MASS[1]))
    observed = (0.3, -0.7)
    widths = (1.8, 1.3)
    def reading(q):
        d = minus(q[0], q[1])
        e = minus(q[0], q[2])
        det = determinant(d, e)
        assert det < 0
        w = (determinant(target, e) / det, determinant(d, target) / det)
        assert max(abs(w[0]*d[i] + w[1]*e[i] - target[i]) for i in (0, 1)) < 2e-16
        center = sum(a*b for a, b in zip(w, observed))
        worst_sigma = sum(abs(a)*b for a, b in zip(w, widths))
        return w, center, worst_sigma, det
    w, center, bound, det = reading(ELEMENTS)
    vertices = []
    for signs in itertools.product((-1, 1), repeat=6):
        charges = [tuple(v + signs[2*i+j]*5e-6 for j,v in enumerate(row)) for i,row in enumerate(ELEMENTS)]
        vertices.append(reading(charges))
    low = min(row[1] - row[2] for row in vertices)
    high = max(row[1] + row[2] for row in vertices)
    independent = math.hypot(w[0]*widths[0], w[1]*widths[1])
    return {"order_85_minus_87": True, "weights": list(w), "nominal_prediction_times_1e13": center,
            "table_rounding_worst_lower_upper_times_1e13": [low, high],
            "largest_nominal_sigma_times_1e13_for_any_correlation": bound,
            "nominal_sigma_times_1e13_if_independent": independent,
            "determinant": det, "differential_Rb_Z_N": list(target),
            "measured_Rb_nominal_combined_sigma_times_1e13": math.hypot(18,34)}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a,b):
            verify(x, y)
    else:
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-16)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    r = calculate()
    target = HERE / "independent_results.json"
    if p.parse_args().write:
        target.write_text(json.dumps(r, indent=2) + "\n", encoding="utf8")
    else:
        verify(r, json.loads(target.read_bytes()))
        print("2950 independent terrestrial-charge elimination, rounding and correlated uncertainty checked.")
