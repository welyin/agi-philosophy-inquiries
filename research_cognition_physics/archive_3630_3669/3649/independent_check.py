import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

from math import erf, erfc, exp, factorial, pi, sqrt


def hermite(n, x):
    out = np.ones_like(x)
    if n == 0:
        return out
    prev, out = out, x
    for k in range(1, n):
        prev, out = out, x*out-k*prev
    return out


def cell_integrals(order, points):
    pdf = np.exp(-points**2/2)/sqrt(2*pi)
    if order == 0:
        return np.diff(np.array([erf(x/sqrt(2))/2 for x in points]))
    primitive = -hermite(order-1, points)*pdf
    return np.diff(primitive)


def predict(order, points, scan, ratio):
    # Exact signed Gaussian weights for a linearly interpolated force scan.
    area = cell_integrals(order, points)
    first = cell_integrals(order+1, points)
    if order:
        first += order*cell_integrals(order-1, points)
    weighted = scan[:-1]*area + np.diff(scan)*(first-points[:-1]*area)/np.diff(points)
    return ratio**order*weighted.sum()/sqrt(factorial(order))


def compute(cfg):
    s1, s2 = cfg["widths"]
    center, distance, offset = cfg["center"], cfg["distance"], cfg["offset"]
    broadening = sqrt(s2*s2-s1*s1)
    ratio = s2/broadening
    points = np.linspace(-cfg["range"],cfg["range"],cfg["cells"]+1)
    positions = center+broadening*points
    max_force = 4/(3*sqrt(3)*offset**2)
    calibration_error = cfg["calibration_error"]

    def force(y):
        # Signed displacement of two equal masses relative to a softened source.
        plus = distance+y/2
        minus = distance-y/2
        return -plus/(plus**2+offset**2)**1.5-minus/(minus**2+offset**2)**1.5

    def direct(width, cent, order, nodes):
        q, w = np.polynomial.hermite.hermgauss(nodes)
        z = sqrt(2)*q
        return np.sum(force(np.asarray(cent)[..., None]+width*z)*w*hermite(order,z),
                      axis=-1)/sqrt(pi*factorial(order))

    scan = direct(s1,positions,0,96)
    scan_difference = np.max(abs(scan-direct(s1,positions,0,80)))
    assert scan_difference < 1e-10
    scan += calibration_error*np.cos(positions*3.7)
    step = (positions[-1]-positions[0])/cfg["cells"]
    curvature_bound = 4*exp(-.5)/sqrt(2*pi)*max_force/s1**2
    tail_probability = erfc(cfg["range"]/sqrt(2))
    base_error = calibration_error+step**2*curvature_bound/8+max_force*sqrt(tail_probability)
    rows = []
    for order in [0,2,4]:
        pred = predict(order,points,scan,ratio)
        true = direct(s2,center,order,128)
        check = direct(s2,center,order,96)
        assert abs(true-check) < 2e-9
        bound = ratio**order*base_error
        assert abs(pred-true) < bound
        rows.append(dict(order=order,from_scan=pred,direct=true,abs_error=abs(pred-true),
                         worst_case_error=bound,direct_crosscheck=abs(true-check)))
    # A finite-window, velocity-dependent force mimicking all of the narrow scan.
    # Impulse is measured in the same lab basis, with hbar=1.
    delta = -sqrt(2)/(4*s2**2)
    coefficient = -2*rows[1]["direct"]/delta
    heldout = rows[1]["direct"]+coefficient*delta
    assert heldout*rows[1]["from_scan"] < 0
    return dict(ground_scan_convergence=scan_difference,
                force_bound=max_force,width_increment=broadening,
                narrow_scan_count=len(scan),rows=rows,
                momentum_force_coefficient=coefficient,competitor_wide_02=heldout,
                momentum_narrow_ground_anomaly=0.,
                backward_amplification_for_q8=exp(.5*broadening**2*8**2))

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute({"widths":[0.23,0.52],"center":0.28,"distance":0.75,"offset":0.6,"cells":1280,"range":7.5,"calibration_error":0.00001})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
