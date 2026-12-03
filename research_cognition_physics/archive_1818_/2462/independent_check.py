"""Source on/off on elliptic pupils. Verify contour areas independently by Fourier modes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def weight(l, e):
    return sum((2*j+1)*(-1)**j*math.comb(2*l-1, l+j)*e**(l+2*j)
               for j in range(l))


def background_free(M, alpha, e):
    return -2*M+(M/alpha)**2*(1+e*e)/(1-e*e)**2


def analytic(M, alpha, e, theta, coefficients):
    correction = 0.
    for n, an in coefficients.items():
        if n%2:
            correction += (2*M*alpha**(n-1)*weight((n+1)//2,e)
                           *(an*np.exp(1j*(n+1)*theta)).real)
    return background_free(M,alpha,e)+correction


def contour_area(M, alpha, e, theta, coefficients, count=1024):
    phase = np.exp(2j*np.pi*np.arange(count)/count)
    z = np.exp(1j*theta)*alpha*(phase+e/phase)
    g = M/z + sum((a*z**n for n,a in coefficients.items()), np.zeros_like(z))
    amplitudes = np.fft.fft(z-g.conj())/count
    return float(np.dot(np.fft.fftfreq(count)*count, abs(amplitudes)**2))


def run():
    alpha, e, M, source_radius, collar = 1., .2, .05, .5, 1.5
    assert source_radius < alpha*(1-e) and alpha*(1+e)<collar
    coefficients = {1:.12, 3:.02, 5:-.004}
    sup = sum(n*abs(a)*collar**(n-1) for n,a in coefficients.items())
    assert M/source_radius**2+sup < 1
    base = background_free(M,alpha,e)
    def check_model(cs, theta):
        actual = contour_area(M,alpha,e,theta,cs)-contour_area(0,alpha,e,theta,cs)
        expected = analytic(M,alpha,e,theta,cs)
        assert abs(actual-expected)<4e-13
        return actual
    for theta in np.linspace(0,np.pi,19):
        check_model({1:.1j,2:.02+.01j,3:.03j,6:-.0001j,7:.00005},theta)
    rows = []
    d = 4*e*(alpha/collar)**2
    for q in (1,2,3,4,6):
        values = [check_model(coefficients, np.pi*j/q) for j in range(q)]
        average = sum(values)/q
        bound = M*sup*(collar/alpha)**2*d**q/(1-d**q)
        assert abs(average-base)<=bound+2e-13
        if q >= 4:
            assert abs(average-base)<3e-13
        rows.append(dict(pupils=q, normalized_observed_mean=round(average,12),
                         residual=round(average-base,12),
                         all_analytic_shear_envelope=round(bound,12)))
    pure_cubic = {3:.02}
    two = [check_model(pure_cubic,theta) for theta in (0.,np.pi/2)]
    assert abs(two[0]-two[1])<1e-13 and abs(two[0]-base)>.0002
    return dict(round=2462,units="areas divided by pi; reference alpha=1",
                alpha=alpha, ellipticity_parameter=e, source_strength=M, source_radius=source_radius,
                independently_bounded_radius=collar, registered_exterior_coefficients=coefficients,
                derivative_bound=round(sup,12), complete_lipschitz_bound=round(sup+M/source_radius**2,12),
                clean_source_area_change=round(base,12), rotated_tests=rows,
                pure_cubic_perpendicular_residuals=[round(x-base,12) for x in two])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    raw = (json.dumps(result,indent=2)+"\n").encode()
    file = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(raw)==json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
