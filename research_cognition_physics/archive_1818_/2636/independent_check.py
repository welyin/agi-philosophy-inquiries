"""Check sampled conformal thermometry and the independent transverse-area degree of freedom."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
KAPPA = math.log(4)


def profile(u, amplitude):
    # sin(pi*u)^4 as a Fourier polynomial: values and first three derivatives.
    constant = 3/8
    jet = [u + amplitude*constant, 1., 0., 0.]
    for magnitude, frequency in [(-1/2, 2*math.pi), (1/8, 4*math.pi)]:
        for order in range(4):
            jet[order] += amplitude*magnitude*frequency**order*math.cos(frequency*u + order*math.pi/2)
    y, y1, y2, y3 = jet
    p = math.exp(KAPPA*y)
    return p, p*KAPPA*y1, p*((KAPPA*y1)**2+KAPPA*y2), p*((KAPPA*y1)**3+3*KAPPA**2*y1*y2+KAPPA*y3)


def cross(points):
    a, b, c, d = points
    return (b-a)*(d-c)/((c-a)*(d-b))


def cross_sample(u, step, amplitude):
    return cross([profile(u+j*step, amplitude)[0] for j in range(4)])


def kernel(u, v, amplitude):
    p, dp, _, _ = profile(u, amplitude)
    q, dq, _, _ = profile(v, amplitude)
    return dp*dq/(p-q)**2


def stress(u, amplitude):
    _, d, d2, d3 = profile(u, amplitude)
    return -(d3/d-1.5*(d2/d)**2)/(24*math.pi)


def check_clock():
    amp = 1/32
    assert 4*math.pi*amp < 1
    for phase in np.linspace(-1, 1, 23):
        for step in (1, 2, 3):
            direct = cross_sample(phase, step, amp)
            assert abs(direct - 1/(4*math.cosh(KAPPA*step/2)**2)) < 1e-13
    for u, v in itertools.combinations(range(-3, 5), 2):
        assert np.isclose(kernel(u, v, amp), kernel(u, v, 0))
    for u in range(-3, 5):
        assert abs(stress(u, amp)-stress(u, 0)) < 1e-13
    holdout = cross_sample(0, 0.5, amp)
    analytic = (math.sinh(KAPPA*(0.5+amp)/2)/math.sinh(KAPPA/2))**2
    assert abs(analytic-holdout) < 1e-13
    assert abs(cross_sample(0, .5, 0) - 2/9) < 1e-13
    excess = stress(.5, amp)-stress(.5, 0)
    assert abs(excess - amp**2 * math.pi**3) < 1e-13
    p = [profile(.17 + .47*j, amp)[0] for j in range(4)]
    assert np.isclose(cross(p), cross([(2*x+1)/(x+1) for x in p]))
    return {"grid_cross_step_1_and_2": ["4/25", "16/289"],
            "half_step_thermal_and_warped": [round(2/9, 12), round(holdout, 12)],
            "c1_half_integer_flux_excess": round(excess, 12),
            "continuous_phase_integer_span_cross_ratios_match": True}


def check_area():
    # Maxwell field components F_ux, F_vx in two different prescribed periodic screens.
    field = np.zeros((4, 4))
    field[0,2], field[1,2] = 2., -0.5
    field -= field.T.copy()
    actions, fluxes, areas = [], [], []
    for radius in (1., 1.25):
        metric = np.diag([0., 0., radius**2, radius**2])
        metric[0,1] = metric[1,0] = -1.
        inverse = np.linalg.inv(metric)
        measure = np.sqrt(-np.linalg.det(metric))
        contraction = np.einsum("mn,mn", field, inverse @ field @ inverse)
        stress_tensor = field @ inverse @ field.T - metric*contraction/4
        actions.append(-measure*contraction/4)
        fluxes.append(measure*stress_tensor[0,0])
        areas.append(measure)
    assert np.allclose(actions, [-1, -1]) and np.allclose(fluxes,[4,4])
    assert np.allclose(areas, [1,25/16])
    return {"maxwell_action_density_same": [float(x) for x in actions],
            "integrated_null_flux_same": [round(float(x),10) for x in fluxes],
            "transverse_unit_period_areas": [1,25/16]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = {**check_clock(), **check_area()}
    path = ROOT / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("2636 independent", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
