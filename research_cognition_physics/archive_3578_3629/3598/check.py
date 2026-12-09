import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

from numpy.polynomial.legendre import leggauss

def compute(spec):
    velocity, scale, high = (spec[k] for k in ("velocity","charge2_U","upper"))
    points, weights = leggauss(128)
    pref = scale/(2*(2*np.pi)**3)
    def angular(lo, hi):
        mu = (hi-lo)*points/2 + (hi+lo)/2
        dw = weights*(hi-lo)/2 * 2*np.pi
        density = pref*dw*4*velocity**2*(1-mu**2)/(1-(velocity*mu)**2)**2
        return mu, density
    mu, density = angular(-1,1)
    coeff = density.sum()
    exact = pref*8*np.pi*((1+velocity**2)*np.arctanh(velocity)/velocity-1)
    np.testing.assert_allclose(coeff, exact)
    _, hidden = angular(*spec["hidden_cos_interval"])
    separation = spec["neutral_pair_separation_along_velocity"]
    rows = []
    for low in spec["lower"]:
        exponent = coeff*np.log(high/low)
        visible = np.exp(-exponent/2)
        # Integrate on the radial coordinate; neutral form factor gives a regular integrand at zero.
        radius = low+(points+1)*(high-low)/2
        radial_weights = weights*(high-low)/2
        form2 = 4*np.sin(separation*radius[:,None]*mu/2)**2
        neutral_norm = np.sum((radial_weights/radius)*(form2@density))
        upper_bound = coeff*separation**2*(high**2-low**2)/2
        assert neutral_norm <= upper_bound
        hidden_overlap = np.exp(-hidden.sum()*np.log(high/low)/2)
        rows.append(dict(lower=low, photon_difference=exponent, comparison_energy=coeff*(high-low),
                         whole_shell_visibility=visible, best_phase_recovered_fidelity=(1+visible)/2,
                         hidden_band_visibility=hidden_overlap, invisible_trace_distance=np.sqrt(-np.expm1(-exponent)),
                         neutral_difference=neutral_norm, neutral_upper_bound=upper_bound))
    return dict(soft_log_coefficient=coeff, analytic=exact, invisible_angular_coefficient=hidden.sum(), shells=rows)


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
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
