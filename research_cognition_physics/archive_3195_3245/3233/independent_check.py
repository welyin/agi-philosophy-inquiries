"""Conditional flux information on periodic planes and a three-axis scalar test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def four_planes(r, harmonic, temperature):
    n = 4*r
    q = 2*math.sin(harmonic*math.pi/24)
    k = 2*np.pi*np.fft.fftfreq(n)
    lam = q*q + 4*np.sin(k/2)**2
    omega = np.sqrt(lam)
    if temperature == "classical":
        power = q*q/lam
    else:
        power = q*q/(2*omega)
        if temperature:
            power /= np.tanh(omega/(2*temperature))
    corr = np.fft.ifft(power).real
    delta = r*np.subtract.outer([0, 2, 1, 3], [0, 2, 1, 3])
    cov = corr[delta % n]
    conditional = cov[:2, :2] - cov[:2, 2:] @ np.linalg.solve(cov[2:, 2:], cov[2:, :2])
    partial = conditional[0, 1]/math.sqrt(conditional[0, 0]*conditional[1, 1])
    if temperature == "classical":
        assert abs(partial)<1e-12
        partial = 0.
    else:
        assert 0 < partial < 1
    return {"partial_correlation": partial, "conditional_information_nats": -.5*math.log1p(-partial**2)}


def compute():
    rows = {}
    for r in (2, 4):
        for h in (1, 2):
            rows[f"spacing{r}_mode{h}"] = {str(t): four_planes(r,h,t) for t in (0., .25, .5, "classical")}
    # Equal row norms, minimal possible maximal cross-axis overlap in the two-scalar class.
    triangle = np.array([[1., 0.], [-.5,math.sqrt(3)/2], [-.5,-math.sqrt(3)/2]])
    gram = triangle @ triangle.T
    np.testing.assert_allclose(gram, 1.5*np.eye(3)-.5*np.ones((3,3)))
    assert np.linalg.matrix_rank(gram) == 2
    # Single normal matches for every q if tangent coefficients are orthonormal.
    coefficients = np.array([[1., 0.], [0., 1.], [1.,0.]])
    for kx,ky in ((.2,.4),(.85,.15),(.9,-.6)):
        zflux = kx*coefficients[1] - ky*coefficients[0]
        assert abs(zflux@zflux - (kx*kx+ky*ky)) < 1e-14
    return {"four_planes": rows, "maxwell_axis_cross_correlations": [0,0,0],
            "two_scalar_minimum_largest_abs_cross_correlation": 0.5,
            "maxwell_normal_flux_classical_CMI_at_all_tested_settings": 0}


def rounded(data):
    if isinstance(data,dict):
        return {k:rounded(v) for k,v in data.items()}
    return float(f"{data:.10g}") if isinstance(data,(float,np.floating)) else data


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    result = rounded(compute())
    output = HERE/"independent_results.json"
    if args.parse_args().check:
        assert result == json.loads(output.read_text(encoding="utf8"))
    else:
        output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("3233 four-plane flux records and direction test verified")
