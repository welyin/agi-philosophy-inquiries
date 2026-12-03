"""Transfer one measured partial width to three finite angular bins of stable daughters."""
import argparse
import json
from fractions import Fraction as F
from math import pi, sqrt
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def moments(lo, hi):
    """Rational enclosures for the two bin primitives; the atanh tail is positive."""
    def primitive(z, power):
        y = z/2
        terms = 24
        a = sum(y**(2*j+1)/(2*j+1) for j in range(terms))
        tail = y**(2*terms+1)/((2*terms+1)*(1-y*y))
        if power == 1:
            return 2*a, 2*(a+tail)
        rational = 2*z/(4-z*z)
        return rational+a, rational+a+tail

    result = []
    for power in (1, 2):
        left, right = primitive(lo,power), primitive(hi,power)
        result.append(((right[0]-left[1])/(hi-lo),(right[1]-left[0])/(hi-lo)))
    return result


def evaluate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE/cfg['parent_source']).read_bytes())
    m = old['mass_light']
    M = old['central_add_mass']
    pstar = old['central_add_momentum']
    bins = [(F(l),F(r)) for l,r in cfg['folded_cosine_bins']]
    means = [moments(lo,hi) for lo,hi in bins]
    (a,b,c), (u,v,w) = zip(*means)
    tau = ((b[0]-a[1])/(c[1]-a[0]),(b[1]-a[0])/(c[0]-a[1]))
    D = u[0]-v[1]+tau[0]*(w[0]-u[1]), u[1]-v[0]+tau[1]*(w[1]-u[0])
    assert F('.02023720548') < D[0] <= D[1] < F('.02023720550')
    t = float(sum(tau)/2)
    weights = np.array([1-t,-1,t])
    nodes, gauss = np.polynomial.legendre.leggauss(40)
    checks = []
    for background in (0j, -1.1+.13j, 2.1+1.3j):
        observations = []
        for lo,hi in bins:
            z = float(lo)+(1+nodes)*float(hi-lo)/2
            x = 4/(4-z*z)
            observations.append(float(gauss @ abs(background+x)**2 / 2))
        contrast = float(weights @ observations)
        assert abs(contrast-float(D[0])) < 2e-13
        checks.append(dict(background_over_g0=[background.real, background.imag],
                           absolute_bin_intensities_over_g0_squared=np.round(observations,9).tolist(),
                           signed_contrast_over_g0_squared=round(contrast,10)))
    delta = cfg['relative_g_error']
    background_bound = cfg['max_constant_amplitude_over_g0']
    alpha_err = cfg['absolute_ratio_error']
    remainder = cfg['other_abs_intensity_error_per_bin_over_g0_squared']
    # x<=2, |partial_alpha x|<=2 for all alpha>=0, both inside the measured interval.
    drift = 4*(background_bound+2*(1+delta))*(1+delta)*alpha_err
    lower = float(D[0])*(1-delta)**2-2*(drift+remainder)
    upper = float(D[1])*(1+delta)**2+2*(drift+remainder)
    assert lower > .011 and upper < .030
    # A crossing-symmetric local four-derivative term can supply an angular z^2 term
    # at this s. Its constant part may be offset by the freely allowed L^4 vertex.
    rival = []
    for lo,hi in bins:
        z = float(lo)+(1+nodes)*float(hi-lo)/2
        rival.append(float(gauss @ (4/(4-z*z)+.5*z*z)**2 / 2))
    other = float(weights @ rival)
    assert other > upper+.02
    s = 4*((M*M-3)+M*M/2)
    assert M < sqrt(s) < min(2*M,4*sqrt(M*M-3))
    return dict(angular_middle_weight=round(t,10), angular_coefficient=round(float(D[0]),10),
                ratio_g0=cfg['illustrative_g0'],
                illustrative_partial_width=round(cfg['illustrative_g0']*pstar/(16*pi),11),
                two_stable_daughters_CM_energy_at_central_calibration=round(sqrt(s),9),
                checks=checks, finite_allowed_contrast_in_units_of_g0_squared=[round(lower,9),round(upper,9)],
                derivative_contact_contrast_same_tree_birth_width=round(other,10),
                inherited_light_mass_window=m)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    path=HERE/'results.json'
    result=json.dumps(evaluate(),indent=2)+'\n'
    if parser.parse_args().check:
        assert path.read_text(encoding='utf8') == result
    else:
        path.write_text(result,encoding='utf8')
    print('absolute partial width and three angular bins verified')
