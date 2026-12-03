"""Finite external clock array: measured quadrupole, tail bound, and a positive-source null pair."""
from hashlib import sha256
from math import sqrt
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss


HERE = Path(__file__).resolve().parent


def run():
    # Dimensionless units: G=1, enclosing radius a=1, transferred mass=1.
    radius, ratio, gap = 3., 1.5, 0.85
    error = 0.00005  # absolute potential error per position and history
    total_variation_bound = 2.
    x = radius**-2
    quadrupole = 3*gap**2
    def inferred(r):
        # Differences between two configurations, each with equal antipodal masses.
        return 2*r**3*(r/(r*r-gap*gap)-1/sqrt(r*r+gap*gap))
    near, far = inferred(radius), inferred(ratio*radius)
    combined = (ratio**2*far-near)/(ratio**2-1)
    tail = 2*total_variation_bound*x**2/(ratio**2*(1-x)*(1-x/ratio**2))
    error_two = 4*radius**3*error*(1+ratio**5)/(ratio**2-1)
    error_one = 4*radius**3*error
    assert abs(combined-quadrupole) < tail
    # Coefficients of a smooth density added to a uniform positive shell.
    modes = [2, 4, 6]
    y = x/ratio**2
    h = np.array([1., -(1/x+1/y), 1/(x*y)])
    leg = [Legendre.basis(mode) for mode in modes]
    angular = np.array([2*(1-p(0))/(2*l+1) for p,l in zip(leg,modes)])
    c = h/angular
    c /= 4*np.sum(abs(c))
    h = angular*c
    # Integrate the actual Newton kernel over the perturbed spherical shell.
    z, weights = leggauss(64)
    phi = np.arange(144)*2*np.pi/144
    nx = np.sqrt(1-z[:,None]**2)*np.cos(phi)
    ny = np.sqrt(1-z[:,None]**2)*np.sin(phi)
    nz = np.broadcast_to(z[:,None], nx.shape)
    delta = sum(coef*(p(nx)-p(ny)) for coef,p in zip(c,leg))
    assert np.max(np.abs(delta)) < 0.51
    rows = []
    for r in [radius, ratio*radius, 2*radius]:
        potentials = [np.sum(weights[:,None]*delta/(2*len(phi)*np.sqrt(r*r+1-2*r*axis)))
                      for axis in (nx,-nx,ny,-ny,nz,-nz)]
        signal = r**3*(potentials[0]+potentials[1]-potentials[2]-potentials[3])/2
        exact = sum(v/r**(l-2) for v,l in zip(h,modes))
        np.testing.assert_allclose(signal, exact, atol=3e-13)
        if r < 2*radius:
            np.testing.assert_allclose(potentials, 0, atol=2e-14)
        rows.append([r, round(signal, 12)])
    assert h[0] != 0 and rows[-1][1] > 0
    return {"pair_true_quadrupole":quadrupole,"near_far_and_combined":list(map(float,(near,far,combined))),
            "one_radius_tail_and_meter_bounds":[2*total_variation_bound*x/(1-x),error_one],
            "two_radius_tail_and_meter_bounds":[tail,error_two],
            "certified_interval":[combined-tail-error_two,combined+tail+error_two],
            "single_potential_error":error,"positive_shell_coefficients":list(c),
            "positive_shell_true_quadrupole_difference":h[0],"null_pair_holdouts":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    content=(json.dumps(run(),indent=2,default=float)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=content:
            raise SystemExit("Finite sensor or shell result differs")
    else:
        path.write_bytes(content)
    print("2300 independent",sha256(content).hexdigest()[:12])
