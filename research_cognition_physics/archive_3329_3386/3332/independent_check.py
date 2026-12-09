"""Oscillator determinant with causal continuation, inclusive elastic packet readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spectrum(eta, levels):
    # Continue the Euclidean oscillator eigenvalues from real x>1 to x=i/eta.
    # The convergent tail uses algebraic cancellation of the two lower orders.
    eta = np.atleast_1d(eta)
    a = 2 * np.arange(levels)[:, None] + 1 + 1j / eta
    z = 1 / a**2
    quotient_minus_one = z**2 * (6 - 4*z + z**2) / (1 - 4*z)
    log_s = np.log1p(quotient_minus_one).sum(axis=0)
    derivative = (24j * z / (eta**2 * a**3 * (1-z) * (1-4*z))).sum(axis=0)
    return log_s, derivative


def packet(b0, velocity, fractional_width, levels):
    nodes, weights = np.polynomial.legendre.leggauss(64)
    sigma = fractional_width*b0
    b = b0 + 6*sigma*nodes
    weights *= np.exp(-18*nodes**2)
    weights /= weights.sum()
    eta = velocity/b**2
    log_s, derivative = spectrum(eta, levels)
    phase_slope = -2*eta/b * derivative.imag
    survival = np.exp(2*log_s.real)
    analytic = np.tanh(math.pi/(2*eta))**8
    assert np.max(abs(analytic - survival)) < 3e-10
    keep = float(weights @ survival)
    conditioned = weights * survival / keep
    point, point_der = spectrum([velocity/b0**2], levels)
    return {"centre_eta": velocity/b0**2, "b0": b0, "relative_rms_width": fractional_width,
            "elastic_fraction": keep, "conditional_mean_b_over_b0": float(conditioned @ (b/b0)),
            "elastic_transverse_impulse": float(conditioned @ phase_slope),
            "central_ray_impulse": float(-2*velocity/b0**3 * point_der[0].imag),
            "central_phase": float(point[0].imag)}


def calculate():
    levels = 8192
    ratios = [.08, .16, .3, .5, .8]
    log_s, deriv = spectrum(ratios, levels)
    coarse, _ = spectrum(ratios, levels//2)
    assert max(abs(log_s-coarse)) < 2e-11
    for i, eta in enumerate(ratios):
        upper, _ = spectrum([eta*(1+1e-5)], levels//2)
        lower, _ = spectrum([eta*(1-1e-5)], levels//2)
        assert abs((upper[0]-lower[0])/(2e-5*eta)-deriv[i]) < 5e-8
    return {"point_data": [{"eta": x, "phase": float(y.imag), "elastic_probability": float(np.exp(2*y.real))}
                           for x,y in zip(ratios,log_s)],
            "packets": [packet(b,v,.05,levels) for b,v in ((.4,.0128),(.5,.04),(.4,.08))],
            "settings": {"oscillator_levels": levels, "initial_wavefront_phase": 0.,
                         "transverse_geometry": "one resolved impact direction, positive b, other spreads neglected",
                         "outcome": "surviving vacuum of all off-diagonal bridge modes of one root"}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-12)
    return a==b


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    output=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Independent oscillator determinants, elastic losses and packet recoil verified")
